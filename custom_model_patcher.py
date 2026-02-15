import gc
import logging
from typing import Protocol

import torch

import comfy.model_management


class CustomModel(Protocol):
    def load(self, load_device=None):
        pass

    def unload(self, offload_device=None):
        pass

    def is_loaded(self) -> bool:
        pass

    def model_size(self) -> int:
        pass


class CustomModelPatcher:
    def __init__(self, model: CustomModel, load_device=None, offload_device=None):
        self.parent = None
        self.model = model
        self.load_device = load_device if load_device is not None else comfy.model_management.get_torch_device()
        self.offload_device = offload_device if offload_device is not None else torch.device("cpu")

    def is_dynamic(self):
        return False

    def model_size(self):
        return self.model.model_size()

    def model_dtype(self):
        return None

    def loaded_size(self):
        return self.model_size() if self.model.is_loaded() else 0

    def current_loaded_device(self):
        return self.load_device

    def model_patches_models(self):
        return []  # We have sub models for patching

    def model_patches_to(self, device_or_dtype):
        pass  # We don't patch models in this implementation

    def detach(self, unpatch_all=True):
        if unpatch_all:
            self.model.unload(self.offload_device)
        return self.model

    def lowvram_patch_counter(self):
        return 0  # We don't patch models. So patch_counter is always 0

    def partially_load(self, device_to, extra_memory=0, force_patch_weights=False):
        logging.info(f"CustomModelPatcher: partially loading model to {device_to}")
        if self.model.is_loaded():
            logging.info("CustomModelPatcher: model is already loaded")
            return 0
        self.model.load(device_to)
        logging.info("CustomModelPatcher: model partially loaded.")
        return self.model_size()

    def partially_unload(self, device_to, memory_to_free=0, force_patch_weights=False):
        logging.info(f"CustomModelPatcher: partially unloading model to {device_to}")
        if not self.model.is_loaded():
            logging.info("CustomModelPatcher: model is already unloaded")
            return 0
        self.model.unload(device_to)
        logging.info("CustomModelPatcher: model partially unloaded.")
        return self.model_size()

    def clone(self):
        n =  CustomModelPatcher(self.model, load_device=self.load_device, offload_device=self.offload_device)
        n.parent = self
        return n

    def is_clone(self, other):
        if hasattr(other, 'model') and self.model is other.model:
            return True
        return False


class SimpleCustomModel:
    def __init__(self, model_loader, size):
        self.model_loader = model_loader
        self.model = None
        self.size = size

    def load(self, load_device=None):
        if self.model is None:
            self.model = self.model_loader()

    def unload(self, offload_device=None):
        if self.model is not None:
            self.model = None
            gc.collect()
            torch.cuda.empty_cache()

    def is_loaded(self) -> bool:
        return self.model is not None

    def model_size(self) -> int:
        return self.size

    def __del__(self):
        self.unload()
