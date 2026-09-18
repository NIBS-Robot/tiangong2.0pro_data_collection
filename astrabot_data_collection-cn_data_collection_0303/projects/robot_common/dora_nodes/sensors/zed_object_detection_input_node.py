import os
import json
import numpy as np
import pyzed.sl as sl
from dora import Node
import pyarrow as pa
from robot_common.utils.dora import DoraImageCodec, RGB8
import cv2

# -------------------------------------------------------------------------
# Environment Variables
# -------------------------------------------------------------------------
IMAGE_WIDTH = int(os.getenv("IMAGE_WIDTH", "640"))
IMAGE_HEIGHT = int(os.getenv("IMAGE_HEIGHT", "480"))
FPS = int(os.getenv("FPS", "30"))
CAMERA_ID = os.getenv("SERIAL_NUMBER", None)

# Object Detection Parameters
DETECTION_CONFIDENCE = int(os.getenv("DETECTION_CONFIDENCE", "60"))
ENABLE_BATCHING_REID = bool(int(os.getenv("ENABLE_BATCHING_REID", "0")))
BATCH_LATENCY = float(os.getenv("BATCH_LATENCY", "3.0"))

# Visualization
VISUALIZE = bool(int(os.getenv("VISUALIZE", "0")))


# -------------------------------------------------------------------------
# ZED Object Detection Setup (without camera initialization)
# -------------------------------------------------------------------------
def setup_zed_object_detection():
    """Initialize ZED object detection using existing camera connection"""
    # NOTE: This assumes the ZED camera is already opened by another node
    # We'll create a separate camera instance just for object detection
    zed = sl.Camera()

    # Initialize parameters - same as the main camera node
    init_params = sl.InitParameters()
    init_params.coordinate_units = sl.UNIT.METER
    init_params.coordinate_system = sl.COORDINATE_SYSTEM.RIGHT_HANDED_Y_UP
    init_params.depth_mode = sl.DEPTH_MODE.NEURAL
    init_params.depth_maximum_distance = 10.0
    init_params.camera_resolution = sl.RESOLUTION.HD720
    init_params.camera_fps = FPS

    # Set camera ID if specified
    if CAMERA_ID is not None:
        try:
            print(
                f"[INFO] Opening ZED camera for object detection with serial number: {CAMERA_ID}"
            )
            init_params.set_from_serial_number(int(CAMERA_ID))
        except ValueError:
            print(f"[WARN] SERIAL_NUMBER={CAMERA_ID} is not an integer, ignoring...")

    # Open camera
    status = zed.open(init_params)
    if status != sl.ERROR_CODE.SUCCESS:
        print(f"[WARN] Could not open ZED camera for object detection: {status}")
        print("[INFO] Will use image-only processing mode")
        return None, None

    # Enable positional tracking
    positional_tracking_parameters = sl.PositionalTrackingParameters()
    zed.enable_positional_tracking(positional_tracking_parameters)

    # Enable object detection
    batch_parameters = sl.BatchParameters()
    if ENABLE_BATCHING_REID:
        batch_parameters.enable = True
        batch_parameters.latency = BATCH_LATENCY
    else:
        batch_parameters.enable = False

    obj_param = sl.ObjectDetectionParameters(
        batch_trajectories_parameters=batch_parameters
    )

    obj_param.detection_model = sl.OBJECT_DETECTION_MODEL.MULTI_CLASS_BOX_ACCURATE

    obj_param.enable_tracking = True
    returned_state = zed.enable_object_detection(obj_param)

    if returned_state != sl.ERROR_CODE.SUCCESS:
        print(
            "enable_object_detection",
            returned_state,
            "\nFalling back to image-only mode.",
        )
        zed.close()
        return None, None

    return zed, obj_param


def convert_objects_to_dict(objects):
    """Convert ZED Objects to serializable dictionary format"""
    objects_data = []

    for obj in objects.object_list:
        # Get 3D bounding box
        bbox_3d = []
        for point in obj.bounding_box:
            bbox_3d.append([point[0], point[1], point[2]])

        # Get 2D bounding box
        bbox_2d = [
            obj.bounding_box_2d[0][0],
            obj.bounding_box_2d[0][1],  # top-left
            obj.bounding_box_2d[1][0],
            obj.bounding_box_2d[1][1],  # bottom-right
        ]

        # Get position
        position = [obj.position[0], obj.position[1], obj.position[2]]

        # Get velocity if available
        velocity = [obj.velocity[0], obj.velocity[1], obj.velocity[2]]

        obj_data = {
            "id": int(obj.id),
            "label": obj.label.name,
            "confidence": float(obj.confidence),
            "position": position,
            "velocity": velocity,
            "bounding_box_3d": bbox_3d,
            "bounding_box_2d": bbox_2d,
            "tracking_state": obj.tracking_state.name,
            "action_state": obj.action_state.name,
        }

        objects_data.append(obj_data)

    return objects_data


def draw_objects_on_image(image, objects_data):
    """Draw detected objects on the image for visualization"""
    vis_image = image.copy()

    for obj in objects_data:
        # Draw 2D bounding box
        bbox_2d = obj["bounding_box_2d"]
        top_left = (int(bbox_2d[0]), int(bbox_2d[1]))
        bottom_right = (int(bbox_2d[2]), int(bbox_2d[3]))

        # Color based on object class
        if obj["label"] == "PERSON":
            color = (0, 255, 0)  # Green for person
        elif obj["label"] in ["CAR", "VEHICLE", "TRUCK"]:
            color = (255, 0, 0)  # Blue for vehicle
        else:
            color = (0, 0, 255)  # Red for other objects

        cv2.rectangle(vis_image, top_left, bottom_right, color, 2)

        # Draw label and confidence
        label_text = f"{obj['label']}: {obj['confidence']:.2f}"
        cv2.putText(
            vis_image,
            label_text,
            (top_left[0], top_left[1] - 10),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.5,
            color,
            2,
        )

        # Draw object ID
        id_text = f"ID: {obj['id']}"
        cv2.putText(
            vis_image,
            id_text,
            (top_left[0], top_left[1] - 25),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.4,
            color,
            1,
        )

    return vis_image


def main():
    """Main function for the ZED object detection input node"""
    print("================================================")
    print("Starting ZED Object Detection Input Node")
    print("================================================")

    # Try to setup ZED object detection
    zed, obj_param = setup_zed_object_detection()

    if zed is not None:
        # Get camera configuration
        camera_config = zed.get_camera_information().camera_configuration
        print(
            f"Camera Resolution: {camera_config.resolution.width}x{camera_config.resolution.height}"
        )
        print(f"Detection Model: {'ACCURATE'}")
        print(f"Batching ReID: {ENABLE_BATCHING_REID}")
        print(f"Detection Confidence: {DETECTION_CONFIDENCE}")

        # Detection runtime parameters
        detection_parameters_rt = sl.ObjectDetectionRuntimeParameters(
            DETECTION_CONFIDENCE
        )
        detection_parameters_rt.object_class_filter = [
            sl.OBJECT_CLASS.VEHICLE,
            sl.OBJECT_CLASS.PERSON,
        ]
        detection_parameters_rt.object_class_detection_confidence_threshold[
            sl.OBJECT_CLASS.PERSON
        ] = DETECTION_CONFIDENCE
        detection_parameters_rt.object_class_detection_confidence_threshold[
            sl.OBJECT_CLASS.VEHICLE
        ] = DETECTION_CONFIDENCE

        # Create matrices for object detection
        objects = sl.Objects()
        runtime_parameters = sl.RuntimeParameters()
        runtime_parameters.confidence_threshold = 50

        # ID tracking for batching
        id_counter = {}
    else:
        print(
            "[WARN] ZED object detection not available - will only process images for visualization"
        )
        detection_parameters_rt = None
        objects = None
        runtime_parameters = None
        id_counter = {}

    # Initialize Dora node
    node = Node()

    # Store the latest image for processing
    latest_image = None

    print("ZED Object Detection Input Node ready - waiting for images...")

    # Main event loop
    for event in node:
        if event["type"] == "INPUT":
            if event["id"] == "stop":
                print("Received stop signal")
                break

            # Process incoming images from ZED camera node
            elif event["id"] in ["left_image", "right_image", "image"]:
                try:
                    # Decode the image from dora format
                    image_pil = DoraImageCodec.decode(event)
                    latest_image = np.array(image_pil)

                    # Convert RGB to BGR for OpenCV processing
                    if latest_image.shape[2] == 3:
                        latest_image = cv2.cvtColor(latest_image, cv2.COLOR_RGB2BGR)

                    print(f"Received image: {latest_image.shape}")

                except Exception as e:
                    print(f"Error processing image: {e}")
                    continue

            # Process on trigger signal for controlled detection rate
            elif event["id"] in ["detect", "tick"]:
                if latest_image is None or zed is None:
                    continue

                # Grab frame from camera for object detection
                if zed.grab(runtime_parameters) == sl.ERROR_CODE.SUCCESS:
                    # Set detection confidence
                    if len(detection_parameters_rt.object_class_filter) == 0:
                        detection_parameters_rt.detection_confidence_threshold = (
                            DETECTION_CONFIDENCE
                        )
                    else:  # if using class filter, set confidence for each class
                        for parameter in detection_parameters_rt.object_class_filter:
                            detection_parameters_rt.object_class_detection_confidence_threshold[
                                parameter
                            ] = DETECTION_CONFIDENCE

                    # Retrieve objects
                    returned_state = zed.retrieve_objects(
                        objects, detection_parameters_rt
                    )

                    if returned_state == sl.ERROR_CODE.SUCCESS:
                        # Handle batching ReID if enabled
                        if ENABLE_BATCHING_REID:
                            for obj in objects.object_list:
                                id_counter[str(obj.id)] = 1

                            # Check if batched trajectories are available
                            objects_batch = []
                            if (
                                zed.get_objects_batch(objects_batch)
                                == sl.ERROR_CODE.SUCCESS
                            ):
                                if len(objects_batch) > 0:
                                    print(
                                        f"Batch processing: {len(id_counter)} objects detected, {len(objects_batch)} after reID"
                                    )
                                    id_counter.clear()

                        # Convert objects to serializable format
                        objects_data = convert_objects_to_dict(objects)

                        # Send detected objects
                        if objects_data:
                            objects_json = json.dumps(objects_data)
                            node.send_output(
                                "detected_objects", pa.array([objects_json])
                            )

                            print(f"Detected {len(objects_data)} objects")
                            for obj in objects_data:
                                print(
                                    f"  - {obj['label']} (ID: {obj['id']}, Conf: {obj['confidence']:.2f})"
                                )

                        # Visualization using the input image
                        if VISUALIZE and latest_image is not None:
                            # Draw objects on the received image
                            vis_image = draw_objects_on_image(
                                latest_image, objects_data
                            )

                            # Resize for display
                            vis_image_resized = cv2.resize(
                                vis_image, (IMAGE_WIDTH, IMAGE_HEIGHT)
                            )

                            cv2.imshow("ZED Object Detection", vis_image_resized)
                            cv2.waitKey(1)

                        # Send processed image with overlaid detections
                        if latest_image is not None and objects_data:
                            annotated_image = draw_objects_on_image(
                                latest_image, objects_data
                            )
                            annotated_image_resized = cv2.resize(
                                annotated_image, (IMAGE_WIDTH, IMAGE_HEIGHT)
                            )

                            # Convert back to RGB for dora encoding
                            annotated_image_rgb = cv2.cvtColor(
                                annotated_image_resized, cv2.COLOR_BGR2RGB
                            )

                            # Encode and send annotated image
                            image_data, image_meta = DoraImageCodec.encode_array(
                                annotated_image_rgb,
                                encoding=RGB8(),
                                src_color_format="rgb",
                            )
                            node.send_output(
                                "annotated_image", image_data, metadata=image_meta
                            )

    # Cleanup
    if VISUALIZE:
        cv2.destroyAllWindows()
    if zed is not None:
        zed.close()
    print("================================================")
    print("ZED Object Detection Input Node stopped")
    print("================================================")


if __name__ == "__main__":
    main()
