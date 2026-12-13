"""02 Pipeline of the receive reference model (files start with a digit, so they are imported here)."""

from importlib import import_module

run_receiver_pipeline = import_module("02_pipeline.01_receiver_pipeline").run_receiver_pipeline
