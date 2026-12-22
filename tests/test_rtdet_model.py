"""Tests for RT-DETR detection model integration."""

from sahi.prediction import ObjectPrediction
from sahi.utils.cv import read_image
from sahi.utils.rtdetr import RTDETRTestConstants, download_rtdetrl_model

MODEL_DEVICE = "cpu"
CONFIDENCE_THRESHOLD = 0.3
IMAGE_SIZE = 640


class TestRTDetrDetectionModel:
    """Test RT-DETR detection model functionality."""

    def test_set_model(self) -> None:
        """Test setting a pre-loaded RT-DETR model."""
        from ultralytics import RTDETR

        from sahi.models.rtdetr import RTDetrDetectionModel

        download_rtdetrl_model()

        rtdetr_model = RTDETR(RTDETRTestConstants.RTDETRL_MODEL_PATH)

        rtdetr_detection_model = RTDetrDetectionModel(
            model=rtdetr_model,
            confidence_threshold=CONFIDENCE_THRESHOLD,
            device=MODEL_DEVICE,
            category_remapping=None,
            load_at_init=True,
        )

        assert rtdetr_detection_model.model is not None

    def test_convert_original_predictions(self) -> None:
        """Test converting RT-DETR predictions to ObjectPrediction."""
        from sahi.models.rtdetr import RTDetrDetectionModel

        # init model
        download_rtdetrl_model()

        rtdetr_detection_model = RTDetrDetectionModel(
            model_path=RTDETRTestConstants.RTDETRL_MODEL_PATH,
            confidence_threshold=CONFIDENCE_THRESHOLD,
            device=MODEL_DEVICE,
            category_remapping=None,
            load_at_init=True,
            image_size=IMAGE_SIZE,
        )

        # prepare image
        image_path = "tests/data/small-vehicles1.jpeg"
        image = read_image(image_path)

        # get raw predictions for reference
        original_results = rtdetr_detection_model.model.predict(image_path, conf=CONFIDENCE_THRESHOLD)[0].boxes
        num_results = len(original_results)

        # perform inference
        rtdetr_detection_model.perform_inference(image)

        # convert predictions to ObjectPrediction list
        rtdetr_detection_model.convert_original_predictions()
        object_prediction_list = rtdetr_detection_model.object_prediction_list

        # compare
        assert len(object_prediction_list) == num_results

        # loop through predictions and check that they are equal
        for i in range(num_results):
            desired_bbox = [
                original_results[i].xyxy[0][0],
                original_results[i].xyxy[0][1],
                original_results[i].xywh[0][2],
                original_results[i].xywh[0][3],
            ]
            desired_cat_id = int(original_results[i].cls[0])
            objectprd = object_prediction_list[i]
            assert isinstance(objectprd, ObjectPrediction)
            assert objectprd.category.id == desired_cat_id
            predicted_bbox = objectprd.bbox.to_xywh()
            margin = 2
            for ind, point in enumerate(predicted_bbox):
                assert point < desired_bbox[ind] + margin and point > desired_bbox[ind] - margin
        for object_prediction in object_prediction_list:
            assert isinstance(object_prediction, ObjectPrediction)
            assert object_prediction.score.value >= CONFIDENCE_THRESHOLD
