"""What both conversions do with a finished .tflite file: make it smaller, and check whether a phone will take it."""
import collections
import os
import sys

from ai_edge_litert.interpreter import Interpreter

# The graphics chips of phones do not know these. A single one of them sends the whole model to the slow processor.
REFUSED = {
    "GATHER_ND", "GATHER", "TOPK_V2", "PACK", "SPLIT", "FLEX_ERF", "ERF", "TRANSPOSE_CONV", "BROADCAST_TO",
}


def halve(source, target):
    """Stores the weights with 16 instead of 32 bits. The phone's graphics chip calculates with 16 bits anyway."""
    from litert_quantizer import qtyping, quantizer, recipe_manager
    from litert_quantizer.algorithm_manager import AlgorithmName
    recipe = recipe_manager.RecipeManager()
    recipe.add_quantization_config(
        regex=".*",
        operation_name=qtyping.TFLOperationName.ALL_SUPPORTED,
        algorithm_key=AlgorithmName.FLOAT_CASTING,
        op_config=qtyping.OpQuantizationConfig(
            weight_tensor_config=qtyping.TensorQuantizationConfig(num_bits=16, dtype=qtyping.TensorDataType.FLOAT),
            compute_precision=qtyping.ComputePrecision.FLOAT,
        ),
    )
    if os.path.exists(target):
        os.remove(target)
    work = quantizer.Quantizer(float_model=source)
    work.load_quantization_recipe(recipe.get_quantization_recipe())
    work.quantize().export_model(target)


def accept(unchecked, output, problem):
    """Gives the checked file its real name. If there is a problem, removes it and ends with that sentence instead."""
    if problem:
        os.remove(unchecked)
        sys.exit(problem)
    os.replace(unchecked, output)


def run(path, picture):
    """Runs the file on this computer. Gives the first output, and why a phone would refuse the file, or None."""
    model = Interpreter(model_path=path, num_threads=8)
    model.allocate_tensors()
    model.set_tensor(model.get_input_details()[0]["index"], picture)
    model.invoke()
    result = model.get_tensor(model.get_output_details()[0]["index"])
    operations = collections.Counter(o["op_name"] for o in model._get_ops_details())
    refused = sorted(REFUSED & set(operations))
    large = sum(len(t["shape"]) > 4 for t in model.get_tensor_details())
    print("Operations:", ", ".join(f"{name} {count}" for name, count in sorted(operations.items())))
    if refused:
        return result, f"It contains operations that a phone's graphics chip refuses: {', '.join(refused)}"
    if large:
        return result, f"It contains {large} tables with more than four dimensions, which graphics chips refuse"
    return result, None
