import gc
import logging

import torch

import comfy.model_management
from .custom_model_patcher import CustomModelPatcher, SimpleCustomModel


class ExampleModel:
    def __init__(self, size_gb):
        self.size_gb = size_gb
        self.model_layer0 = None
        self.model_layer1 = None
        self.model_layer2 = None
        self.model_layer3 = None

    def load(self, load_device=None):
        if self.model_layer0 is None:
            logging.info(f"Loading ExampleModel of size {self.size_gb} GB on device {load_device}...")
            self.model_layer0 = torch.zeros(self.size_gb * 256, 256, 1024, device=load_device)
            self.model_layer1 = torch.zeros(self.size_gb * 256, 256, 1024, device=load_device)
            self.model_layer2 = torch.zeros(self.size_gb * 256, 256, 1024, device=load_device)
            self.model_layer3 = torch.zeros(self.size_gb * 256, 256, 1024, device=load_device)

    def unload(self, offload_device=None):
        if self.model_layer0 is not None:
            self.model_layer0 = None
            self.model_layer1 = None
            self.model_layer2 = None
            self.model_layer3 = None
            gc.collect()
            torch.cuda.empty_cache()

    def is_loaded(self) -> bool:
        return self.model_layer0 is not None

    def model_size(self) -> int:
        return self.size_gb * 1024 * 1024 * 1024

    def __del__(self):
        self.unload()


class ExampleModelNode:
    @classmethod
    def INPUT_TYPES(s):
        return {
            "required": {
                "size_gb": ("INT", {"default": 10, "min": 1, "max": 100, "step": 1}),
            },
        }

    RETURN_TYPES = ("EXAMPLE_MODEL",)
    RETURN_NAMES = ("model",)
    FUNCTION = "execute"
    CATEGORY = "CustomModelPatcher"

    def execute(self, size_gb):
        return (CustomModelPatcher(ExampleModel(size_gb)),)


class ExampleModel2Node:
    @classmethod
    def INPUT_TYPES(s):
        return {
            "required": {
                "size_gb": ("INT", {"default": 10, "min": 1, "max": 100, "step": 1}),
            },
        }

    RETURN_TYPES = ("EXAMPLE_MODEL_2",)
    RETURN_NAMES = ("model",)
    FUNCTION = "execute"
    CATEGORY = "CustomModelPatcher"

    def execute(self, size_gb):
        def model_loader():
            model = torch.zeros(size_gb * 256, 1024, 1024, device="cuda")
            return model

        return (CustomModelPatcher(SimpleCustomModel(model_loader, size=size_gb * 1024 * 1024 * 1024)),)


class ExampleModelShapeNode:
    @classmethod
    def INPUT_TYPES(s):
        return {
            "required": {
                "model": ("EXAMPLE_MODEL",),
                "seed": ("INT", {"default": 0, "min": 0, "max": 0xffffffffffffffff, "step": 1}),
            },
        }

    RETURN_TYPES = ("STRING",)
    RETURN_NAMES = ("shape",)
    FUNCTION = "execute"
    CATEGORY = "CustomModelPatcher"

    def execute(self, model, seed):
        model = model.clone()  # this model variable is CustomModelPatcher
        comfy.model_management.load_models_gpu([model])
        example_model = model.model  # this is the actual ExampleModel instance
        model_layer0_tensor = example_model.model_layer0  # this is the actual tensor
        model_layer1_tensor = example_model.model_layer1  # this is the actual tensor
        model_layer2_tensor = example_model.model_layer2  # this is the actual tensor
        model_layer3_tensor = example_model.model_layer3  # this is the actual tensor
        return (f"layer0={model_layer0_tensor.shape}, layer1={model_layer1_tensor.shape}, layer2={model_layer2_tensor.shape}, layer3={model_layer3_tensor.shape}",)


class ExampleModel2ShapeNode:
    @classmethod
    def INPUT_TYPES(s):
        return {
            "required": {
                "model": ("EXAMPLE_MODEL_2",),
                "seed": ("INT", {"default": 0, "min": 0, "max": 0xffffffffffffffff, "step": 1}),
            },
        }

    RETURN_TYPES = ("STRING",)
    RETURN_NAMES = ("shape",)
    FUNCTION = "execute"
    CATEGORY = "CustomModelPatcher"

    def execute(self, model, seed):
        model = model.clone()  # this model variable is CustomModelPatcher
        comfy.model_management.load_models_gpu([model])
        simple_custom_model = model.model  # this is the actual SimpleCustomModel instance
        model_tensor = simple_custom_model.model  # this is the actual model returned by the model_loader function
        return (str(model_tensor.shape),)

