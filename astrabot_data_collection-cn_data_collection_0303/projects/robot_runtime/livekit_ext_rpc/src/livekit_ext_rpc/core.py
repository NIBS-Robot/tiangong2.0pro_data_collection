import asyncio
import logging
import uuid
import json
from typing import Optional, Dict, Set, Union

from livekit import rtc
import livekit_ext_rpc

from livekit_ext_rpc.error import ExtRpcError
from livekit_ext_rpc.handler import ExtRpcInvocationData, ExtRpcHandler
from livekit_ext_rpc.utils import decode_bytes, proto_to_str, str_to_proto
from livekit_ext_rpc.handler import LIVEKIT_RPC_BYTE_LIMIT, DEFAULT_TIMEOUT_DURATION
import livekit_ext_rpc.livekit_ext_rpc_pb2 as rpc_proto

logger = logging.getLogger(__name__)


class ExtRpcService:
    """"""

    ATTR_KEY = str("ext_rpc")

    def __init__(self):
        # LiveKit room reference
        self._room: Optional[rtc.Room] = None

        # Method registry {method -> handler}
        self._methods: Dict[str, ExtRpcHandler] = {}

        # Pending request for RPC caller {id -> future}
        self._pending_requests: Dict[str, asyncio.Future] = {}

        # Pending response for RPC callee {id -> method}
        self._pending_responses: Dict[str, str] = {}

        # Active task to to prevent garbage collection
        self._active_tasks: Set[asyncio.Task] = set()

        # Version synchronization
        self._version = livekit_ext_rpc.__version__

        # Handlers registered flag
        self._handlers_registered: bool = False

    def _on_state_changed(self, state: rtc.ConnectionState):
        """Handle room connection state change"""
        if state == rtc.ConnectionState.CONN_CONNECTED:
            self._register_handlers()
            logger.info("ExtRpcService Connected")

        elif state == rtc.ConnectionState.CONN_DISCONNECTED:
            self._drain_pending_tasks()
            logger.info("ExtRpcService Disconnected")

    def _register_handlers(self):
        """Register RPC and stream handlers"""
        if self._handlers_registered:
            return

        self._handlers_registered = True
        self._room.local_participant.register_rpc_method(
            method_name="_rpc_handshake", handler=self._handle_rpc_handshake
        )

        self._room.local_participant.register_rpc_method(
            method_name="_rpc_process", handler=self._handle_rpc_process
        )

        self._room.register_byte_stream_handler(
            topic="_stream_request", handler=self._on_stream_request
        )

        self._room.register_byte_stream_handler(
            topic="_stream_response", handler=self._on_stream_response
        )

    def _drain_pending_tasks(self):
        """Cleanup pending requests and responses"""
        if self._pending_requests:
            for request in self._pending_requests.values():
                if not request.done():
                    request.cancel()

        self._pending_requests.clear()
        self._pending_responses.clear()

    def _on_stream_request(self, reader, participant_identity):
        """Launch background task to handle stream resquest"""
        task = asyncio.create_task(
            self._handle_stream_request(reader=reader, identity=participant_identity)
        )
        self._active_tasks.add(task)
        task.add_done_callback(lambda t: self._active_tasks.remove(t))

    def _on_stream_response(self, reader, participant_identity):
        """Launch background task to handle stream response"""
        task = asyncio.create_task(
            self._handle_stream_response(reader=reader, identity=participant_identity)
        )
        self._active_tasks.add(task)
        task.add_done_callback(lambda t: self._active_tasks.remove(t))

    async def _handle_rpc_handshake(self, data: rtc.RpcInvocationData) -> str:
        """Handle incoming handshake request"""
        handshake_resp = rpc_proto.RpcHandshakeResponse()

        try:
            handshake_req = str_to_proto(data.payload, rpc_proto.RpcHandshakeRequest)
            handshake_resp.id = handshake_req.id
            method = self._methods.get(handshake_req.method)
            logger.info(
                f"Handshaked\tmethod {handshake_req.method}\tfor request {handshake_req.id}"
            )

            if handshake_req.version != self._version:
                raise ExtRpcError._built_in(ExtRpcError.ErrorCode.VERSION_NOT_SYNC)
            elif not method:
                raise ExtRpcError._built_in(ExtRpcError.ErrorCode.METHOD_NOT_FOUND)
            else:
                self._pending_responses[handshake_req.id] = handshake_req.method
                if getattr(method, "_expect_large_payload", False):
                    handshake_resp.use_stream = True

        except ExtRpcError as error:
            handshake_resp.error.CopyFrom(error._to_proto())

        return proto_to_str(handshake_resp)

    async def _handle_rpc_process(self, data: rtc.RpcInvocationData) -> str:
        """Handle incoming process request"""
        process_resp = rpc_proto.RpcProcessResponse()

        try:
            process_req = str_to_proto(data.payload, rpc_proto.RpcProcessRequest)
            process_resp = await self._get_response(
                identity=data.caller_identity,
                request=process_req,
            )
        except ExtRpcError as error:
            process_resp.error.CopyFrom(error._to_proto())

        return proto_to_str(process_resp)

    async def _handle_stream_request(
        self,
        reader: rtc.ByteStreamReader,
        identity: str,
    ) -> None:
        """Handler incoming stream request"""
        stream_req = rpc_proto.RpcProcessRequest()
        stream_resp = rpc_proto.RpcProcessResponse()

        try:
            stream_byte = await self._read_stream_bytes(reader)
            stream_req.ParseFromString(stream_byte)

            stream_resp = await self._get_response(
                identity=identity,
                request=stream_req,
            )
        except ExtRpcError as error:
            stream_resp.error.CopyFrom(error._to_proto())

        try:
            await self._write_stream_bytes(
                data=stream_resp.SerializeToString(),
                name=f"_stream_response_{stream_resp.id}",
                topic="_stream_response",
                identity=identity,
            )
        except ExtRpcError as error:
            logger.exception(f"Failed to write stream to {identity}: {error.data}")
        else:
            logger.info(f"Sent stream response back to {identity}")

    async def _handle_stream_response(
        self,
        reader: rtc.ByteStreamReader,
        identity: str,
    ) -> None:
        """Handler incoming stream response"""
        stream_resp = rpc_proto.RpcProcessResponse()

        try:
            stream_byte = await self._read_stream_bytes(reader)
            stream_resp.ParseFromString(stream_byte)
        except ExtRpcError as error:
            logger.exception(f"Failed to read stream from {identity}: {error.data}")
        else:
            logger.info(f"Received stream response from {identity}")
            future = self._pending_requests.get(stream_resp.id)

            if not future or future.done():
                logger.warning("Stream promise already fulfilled")
            else:
                logger.info(f"Set result for request {stream_resp.id}")
                future.set_result(stream_resp)

    async def _get_response(
        self,
        identity: str,
        request: rpc_proto.RpcProcessRequest,
    ) -> rpc_proto.RpcProcessResponse:
        """Invoke handler and retrieve response"""
        response = rpc_proto.RpcProcessResponse()
        response.id = request.id

        method = self._pending_responses.get(request.id)
        handler = self._methods.get(method)

        if not method:
            raise ExtRpcError._built_in(ExtRpcError.ErrorCode.REQ_ID_NOT_FOUND)
        elif not handler:
            self._pending_responses.pop(request.id, None)
            raise ExtRpcError._built_in(ExtRpcError.ErrorCode.METHOD_NOT_FOUND)
        else:
            try:
                process_data = ExtRpcInvocationData(
                    request_id=request.id,
                    caller_identity=identity,
                    payload=request.payload,
                    timeout_ms=request.timeout_ms,
                )
                logger.info(f"Invoked for request {request.id}")
                response.payload = await handler(process_data)
                logger.info(f"Completed for request {request.id}")
            except Exception as e:
                raise ExtRpcError._built_in(
                    ExtRpcError.ErrorCode.METHOD_EXCEPTION, str(e)
                )
            finally:
                self._pending_responses.pop(request.id, None)

        return response

    async def _read_stream_bytes(
        self,
        reader: rtc.ByteStreamReader,
    ) -> bytes:
        """Read bytestream with exception handling"""
        try:
            payload = bytearray()
            async for chunk in reader:
                payload.extend(chunk)
            return bytes(payload)
        except Exception as e:
            raise ExtRpcError._built_in(ExtRpcError.ErrorCode.BYTE_STREAM_ERROR, str(e))

    async def _write_stream_bytes(
        self,
        data: bytes,
        name: str,
        topic: str,
        identity: str,
    ) -> None:
        """Write bytestream with exception handling"""
        writer: Optional[rtc.ByteStreamWriter] = None

        try:
            writer = await self._room.local_participant.stream_bytes(
                name=name, topic=topic, destination_identities=[identity]
            )
            await writer.write(data)

        except Exception as e:
            raise ExtRpcError._built_in(ExtRpcError.ErrorCode.BYTE_STREAM_ERROR, str(e))
        finally:
            if writer is not None:
                await writer.aclose()

    def _check_response(
        self,
        request_id: str,
        response: rpc_proto.RpcProcessResponse,
    ) -> None:
        """Check response error and id match"""
        if response.HasField("error"):
            raise ExtRpcError._from_proto(response.error)
        elif response.id != request_id:
            raise ExtRpcError._built_in(ExtRpcError.ErrorCode.REQ_ID_NOT_MATCH)

    def _enforce_connection(self) -> None:
        """Enforce room connection, raise error if not connected"""
        if (
            self._room is None
            or self._room.connection_state != rtc.ConnectionState.CONN_CONNECTED
        ):
            logger.error("This function can only be called after room is connected")
            raise ExtRpcError._built_in(ExtRpcError.ErrorCode.EXECUTION_ORDER_ERROR)

    def setup_room(self, room: rtc.Room):
        """
        Setup room reference and event handler

        Note: Prefer to call BEFORE room connection
        """
        self._room = room

        if room.connection_state == rtc.ConnectionState.CONN_CONNECTED:
            self._register_handlers()
            logger.info("ExtRpcService Connected")

        self._room.on("connection_state_changed", self._on_state_changed)

    def register_method(self, method: str, handler: ExtRpcHandler):
        """Register an RPC method handler"""
        self._methods[method] = handler
        logger.info(f"Registered RPC method: {method}")

    async def set_local_methods(self):
        """
        Update the available RPC method names for the local participant

        Note: MUST CALL AFTER room connection
        """
        self._enforce_connection()

        logger.info(f"setting local methods: {self._methods}")
        await self._room.local_participant.set_attributes(
            {self.ATTR_KEY: json.dumps(list(self._methods.keys()))}
        )

    def get_remote_methods(self) -> Dict[str, list[str]]:
        """
        Retrieve the available RPC method names for each remote participant

        Note: MUST CALL AFTER room connection
        """
        self._enforce_connection()

        methods: Dict[str, list[str]] = {}

        for identity, participant in self._room.remote_participants.items():
            avail = participant.attributes.get(self.ATTR_KEY)
            methods[identity] = json.loads(avail) if avail else []

        return methods

    async def perform_rpc(
        self,
        *,
        identity: str,
        method: str,
        payload: bytes,
        timeout_ms: Optional[int] = None,
    ) -> bytes:
        """
        Initiate an Extended RPC call to a remote participant.

        Args:
            identity (str): The identity of the destination
            method (str): The method name to call
            payload (bytes): The request payload
            timeout_ms (Optional[int]): Timeout for receiving a response

        Returns:
            bytes: The response payload

        Raises:
            ExtRpcError: Error code and message
        """

        # Generate unique request ID
        request_id = str(uuid.uuid4())

        # Configure timeout duration
        if timeout_ms is None:
            timeout_ms = DEFAULT_TIMEOUT_DURATION

        # Initiate RPC handshake
        use_stream = await self._perform_rpc_handshake(
            request_id=request_id,
            identity=identity,
            method=method,
        )

        # Dynamic RPC process
        return await self._perform_rpc_process(
            request_id=request_id,
            identity=identity,
            payload=payload,
            use_stream=use_stream,
            timeout_ms=timeout_ms,
        )

    async def _perform_rpc_handshake(
        self,
        *,
        request_id: str,
        identity: str,
        method: str,
    ) -> bool:
        """Send handshake request and check handshake response"""
        handshake_req: Union[str, rpc_proto.RpcHandshakeRequest] = ""
        handshake_resp: Union[str, rpc_proto.RpcHandshakeResponse] = ""

        # Prepare handshake request
        handshake_req = rpc_proto.RpcHandshakeRequest(
            id=request_id, method=method, version=self._version
        )
        handshake_req = proto_to_str(handshake_req)

        # Send handshake request to destination
        try:
            handshake_resp = await self._room.local_participant.perform_rpc(
                destination_identity=identity,
                method="_rpc_handshake",
                payload=handshake_req,
            )
        except rtc.RpcError as error:
            raise ExtRpcError._from_livekit(error)

        # Check handshake response for optional error
        handshake_resp = str_to_proto(handshake_resp, rpc_proto.RpcHandshakeResponse)
        self._check_response(request_id=request_id, response=handshake_resp)

        return handshake_resp.use_stream

    async def _perform_rpc_process(
        self,
        *,
        request_id: str,
        identity: str,
        payload: bytes,
        use_stream: bool,
        timeout_ms: int,
    ) -> bytes:
        """Send process request, select process mode, and check process response"""
        process_resp = rpc_proto.RpcProcessResponse()
        process_req = rpc_proto.RpcProcessRequest(
            id=request_id, payload=payload, timeout_ms=timeout_ms
        )
        process_req = process_req.SerializeToString()

        # Determine process mode based on size and flag
        if len(process_req) > LIVEKIT_RPC_BYTE_LIMIT or use_stream:
            logger.info(f"Performing bytestream for request {request_id}")
            process_resp = await self._process_via_bytestream(
                request_id=request_id,
                identity=identity,
                payload=process_req,
                timeout_ms=timeout_ms,
            )
        else:
            logger.info(f"Performing RPC for request {request_id}")
            process_resp = await self._process_via_rpc(
                identity=identity,
                payload=process_req,
                timeout_ms=timeout_ms,
            )

        # Check process response for oneof error
        self._check_response(request_id=request_id, response=process_resp)

        return process_resp.payload

    async def _process_via_rpc(
        self,
        *,
        identity: str,
        payload: bytes,
        timeout_ms: int,
    ) -> rpc_proto.RpcProcessResponse:
        """Process a request using built-in RPC"""
        resp = rpc_proto.RpcProcessResponse()

        try:
            resp_str = await self._room.local_participant.perform_rpc(
                destination_identity=identity,
                method="_rpc_process",
                payload=decode_bytes(payload),
                response_timeout=timeout_ms / 1000,  # in seconds
            )
            resp = str_to_proto(resp_str, rpc_proto.RpcProcessResponse)
        except rtc.RpcError as error:
            resp.error.CopyFrom(ExtRpcError._from_livekit(error)._to_proto())

        return resp

    async def _process_via_bytestream(
        self,
        *,
        request_id: str,
        identity: str,
        payload: bytes,
        timeout_ms: int,
    ) -> rpc_proto.RpcProcessResponse:
        """
        Process a request using bytestream method

        Send payload over stream, track corresponding response
        with async future, wait for the specific timeout
        """
        resp = rpc_proto.RpcProcessResponse()

        future = asyncio.Future()
        self._pending_requests[request_id] = future

        try:
            await self._write_stream_bytes(
                data=payload,
                name=f"_stream_request_{request_id}",
                topic="_stream_request",
                identity=identity,
            )
            try:
                resp = await asyncio.wait_for(
                    fut=future,
                    timeout=timeout_ms / 1000,  # in seconds
                )
            except asyncio.TimeoutError:
                raise ExtRpcError._built_in(ExtRpcError.ErrorCode.RESPONSE_TIMEOUT)
            except asyncio.CancelledError:
                raise ExtRpcError._built_in(ExtRpcError.ErrorCode.RESPONSE_CANCELED)
            finally:
                self._pending_requests.pop(request_id, None)

        except ExtRpcError as error:
            resp.error.CopyFrom(error._to_proto())
        except Exception as e:
            resp.error.CopyFrom(
                ExtRpcError._built_in(
                    ExtRpcError.ErrorCode.UNKNOWN_ERROR, str(e)
                )._to_proto()
            )

        return resp
