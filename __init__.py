import torch
from PIL import Image, ImageDraw
from torchvision.transforms import ToPILImage, ToTensor
import comfy.model_management


class DrawSolidBBoxes:
    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "bboxes": ("BOUNDING_BOX",),
            },
            "optional": {
                "image": ("IMAGE",),
            },
        }

    RETURN_TYPES = ("IMAGE",)
    FUNCTION = "execute"
    CATEGORY = "image"

    def execute(self, bboxes, image=None):
        # Normalize bbox input
        B = image.shape[0] if image is not None else 1

        if isinstance(bboxes, dict):
            bboxes = [[bboxes]]
        elif not isinstance(bboxes, list) or not bboxes:
            bboxes = [[]]
        elif isinstance(bboxes[0], dict):
            bboxes = [bboxes]

        if len(bboxes) == 1:
            bboxes = bboxes * B
        bboxes = (bboxes + [[]] * B)[:B]

        # Create blank image if none supplied
        if image is None:
            B = len(bboxes)
            max_w = max(
                (int(d["x"] + d["width"]) for frame in bboxes for d in frame),
                default=512,
            )
            max_h = max(
                (int(d["y"] + d["height"]) for frame in bboxes for d in frame),
                default=512,
            )
            image = torch.zeros((B, max_h, max_w, 3), dtype=torch.float32)

        outputs = []

        for i in range(B):
            img = ToPILImage()(image[i].movedim(-1, 0))
            draw = ImageDraw.Draw(img)

            for d in bboxes[i]:
                x1 = d["x"]
                y1 = d["y"]
                x2 = x1 + d["width"]
                y2 = y1 + d["height"]

                draw.rectangle(
                    [x1, y1, x2, y2],
                    fill=(255, 255, 255),
                )

            outputs.append(
                ToTensor()(img)
                .unsqueeze(0)
                .movedim(1, -1)
            )

        out = torch.cat(outputs, dim=0).to(
            comfy.model_management.intermediate_device()
        )

        return (out,)


NODE_CLASS_MAPPINGS = {
    "DrawSolidBBoxes": DrawSolidBBoxes,
}

NODE_DISPLAY_NAME_MAPPINGS = {
    "DrawSolidBBoxes": "Draw Solid BBoxes",
}