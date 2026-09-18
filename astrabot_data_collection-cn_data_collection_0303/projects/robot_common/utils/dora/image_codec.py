import numpy as np
from PIL import Image
import pyarrow as pa
from dataclasses import dataclass
from typing import Literal
from abc import ABC, abstractmethod
from loguru import logger
from typing import Any
import deprecated


class ImageEncoding(ABC):
    """Base Image Encoding class"""

    _value: str

    @abstractmethod
    def encode(self, image: Image.Image) -> tuple[pa.Array, dict]:
        """Encode an image to a pyarrow array and metadata

        Args:
            image: PIL Image object

        Returns:
            Tuple of (pyarrow array, metadata dict)
        """
        pass

    @abstractmethod
    def decode(self, storage: pa.Array, width: int, height: int) -> Image.Image:
        """Decode a pyarrow array to an image

        Args:
            storage: pyarrow array
            width: width of the image
            height: height of the image

        Returns:
            PIL Image object
        """
        pass


@dataclass(kw_only=True)
class BGR8(ImageEncoding):
    _value = "bgr8"

    def encode(self, image: Image.Image) -> tuple[pa.Array, dict]:
        rgb_array = np.array(image.convert("RGB"))
        bgr_array = rgb_array[:, :, ::-1]
        return pa.array(bgr_array.ravel(), type=pa.uint8()), {"encoding": "bgr8"}

    def decode(self, storage: pa.Array, width: int, height: int) -> Image.Image:
        frame = storage.to_numpy().astype(np.uint8).reshape((height, width, 3))
        frame = frame[:, :, ::-1]  # BGR to RGB
        return Image.fromarray(frame)


@dataclass(kw_only=True)
class RGB8(ImageEncoding):
    _value = "rgb8"

    def encode(self, image: Image.Image) -> tuple[pa.Array, dict]:
        rgb_array = np.array(image.convert("RGB"))
        return pa.array(rgb_array.ravel(), type=pa.uint8()), {"encoding": "rgb8"}

    def decode(self, storage: pa.Array, width: int, height: int) -> Image.Image:
        frame = storage.to_numpy().astype(np.uint8).reshape((height, width, 3))
        return Image.fromarray(frame)


class DoraImageCodec:
    """Encoder and decoder for Dora image data"""

    @staticmethod
    def _get_encoding_from_str(encoding_str: str, metadata: dict) -> ImageEncoding:
        match encoding_str:
            case BGR8._value:
                return BGR8()
            case RGB8._value:
                return RGB8()
            case _:
                raise ValueError(f"Unsupported image encoding: {encoding_str}")

    @staticmethod
    def decode(event: dict[str, Any]) -> Image.Image:
        """
        Decode a Dora image input event to a PIL Image.

        Args:
            event: The Dora input event containing image data and metadata

        Returns:
            PIL Image object

        Raises:
            ValueError: If the event is not a valid image input or encoding is unsupported
        """
        if event["type"] != "INPUT":
            raise ValueError("Event is not an INPUT type")

        try:
            data_type: str = event["metadata"]["data_type"]
            encoding_str = data_type.split("/")[-1]
        except Exception:

            @deprecated.deprecated(
                reason="Failed to get data type info, assuming RGB encoding, please use DoraImageCodec for image encoding"
            )
            def _encoding_str_rgb8():
                return "rgb8"

            encoding_str = _encoding_str_rgb8()
            logger.warning("Failed to get data type info, assuming RGB encoding")
            encoding_str = "rgb8"

        try:
            metadata: dict = event["metadata"]

            # Get image dimensions from shape or fallback to width/height
            if "shape" in metadata:
                height, width = metadata["shape"][:2]
            else:
                raise ValueError("Event metadata does not contain image dimensions")

            storage = event["value"]

            encoding = DoraImageCodec._get_encoding_from_str(encoding_str, metadata)
            return encoding.decode(storage, width, height)

        except KeyError as e:
            raise ValueError(f"Missing required metadata field: {e}")
        except Exception as e:
            raise ValueError(f"Failed to decode image: {str(e)}")

    @staticmethod
    def encode_array(
        image: np.ndarray,
        encoding: ImageEncoding,
        src_color_format: Literal["bgr", "rgb"] = "bgr",
    ) -> tuple[pa.Array, dict]:
        """Encode numpy array image to Dora format

        Args:
            image: numpy array image
            encoding: target encoding format
            src_color_format: color format of input image ("bgr" or "rgb")

        Returns:
            Tuple of (pyarrow array, metadata dict)
        """
        image = DoraImageCodec._cv2_to_pil(image, src_color_format)
        return DoraImageCodec.encode(image, encoding)

    @staticmethod
    def encode(
        image: Image.Image | np.ndarray,
        encoding: ImageEncoding,
    ) -> tuple[pa.Array, dict]:
        """
        Encode a PIL Image or cv2 image (numpy array) to Dora format.

        Args:
            image: PIL Image or cv2 image (numpy array) to encode
            encoding: Target encoding format
            cv2_color_format: Color format of cv2 image ("bgr" or "rgb")

        Returns:
            Tuple of (pyarrow array, metadata dict)

        Raises:
            ValueError: If encoding is unsupported or image conversion fails
        """
        data, meta = encoding.encode(image)

        width, height = image.size
        meta.update(
            {
                "data_type": f"image/{encoding._value}",
                "width": width,
                "height": height,
                "shape": [height, width, 3],
            }
        )
        return data, meta

    @staticmethod
    def _cv2_to_pil(
        cv2_image: np.ndarray, cv2_color_format: str = "bgr"
    ) -> Image.Image:
        """
        Convert a cv2 image (numpy array) to PIL Image.

        Args:
            cv2_image: cv2 image as numpy array (height, width, channels)
            cv2_color_format: Color format of input cv2 image ("bgr" or "rgb")

        Returns:
            PIL Image object

        Raises:
            ValueError: If image format is invalid
        """
        if not isinstance(cv2_image, np.ndarray):
            raise ValueError("Input must be a numpy array")

        if len(cv2_image.shape) != 3:
            raise ValueError("Input must be a 3D array (height, width, channels)")

        channels = cv2_image.shape[2]

        if channels != 3:
            raise ValueError("Input must have 3 channels (RGB or BGR)")

        # Ensure uint8 format
        if cv2_image.dtype != np.uint8:
            cv2_image = cv2_image.astype(np.uint8)

        # Convert BGR to RGB if needed
        if cv2_color_format.lower() == "bgr":
            rgb_array = cv2_image[:, :, ::-1]
        else:
            rgb_array = cv2_image

        # Convert to PIL Image
        return Image.fromarray(rgb_array)
