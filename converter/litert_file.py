"""What both conversions do with a finished .tflite file: make it smaller, and check whether a phone will take it."""
import collections
import math
import os
import sys

import numpy as np
from ai_edge_litert import schema_py_generated as schema
from ai_edge_litert.interpreter import Interpreter

# The graphics chips of phones do not know these. A single one of them sends the whole model to the slow processor.
REFUSED = {
    "GATHER_ND", "GATHER", "TOPK_V2", "PACK", "SPLIT", "FLEX_ERF", "ERF", "TRANSPOSE_CONV", "BROADCAST_TO",
}

# Phones calculate with 16 bits, where sums over many points of a picture become coarse or too large. That gives wrong
# numbers without any error message, so such averages have to be taken in small steps.
MOST_POINTS_AT_ONCE = 100

NAMES = {code: name for name, code in vars(schema.BuiltinOperator).items() if not name.startswith("_")}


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


def read(path):
    """The file's own tables."""
    with open(path, "rb") as file:
        return schema.ModelT.InitFromPackedBuf(bytearray(file.read()), 0)


def operations(model):
    """Every operation in the file as (name, operation, the part of the file it belongs to)."""
    for graph in model.subgraphs:
        for operation in graph.operators:
            code = model.operatorCodes[operation.opcodeIndex]
            name = NAMES[max(code.builtinCode, code.deprecatedBuiltinCode)]
            if name == "CUSTOM":
                name = code.customCode.decode().upper()
            yield name, operation, graph


def points_at_once(model, name, operation, graph):
    """Over how many points an average or a sum goes, 0 for other operations.

    Tables with three dimensions hold for each point the numbers that describe it: batch, point, number. Averaging those
    numbers is layer normalisation. It does not count, because phones do it well: the ready-made Depth Anything 3 Small
    of litert-community has the same ones and was compared on a phone's graphics chip.
    """
    if name == "AVERAGE_POOL_2D":
        return operation.builtinOptions.filterHeight * operation.builtinOptions.filterWidth
    if name in ("MEAN", "SUM"):
        shape = graph.tensors[operation.inputs[0]].shape
        data = model.buffers[graph.tensors[operation.inputs[1]].buffer].data
        axes = {int(axis) % len(shape) for axis in np.frombuffer(bytes(data), np.int32)}
        if len(shape) == 3:
            axes.discard(2)
        return math.prod(int(shape[axis]) for axis in axes)
    return 0


def problems(model):
    """Why a phone's graphics chip would refuse the file or calculate it wrongly. One sentence each."""
    found = []
    refused = sorted(REFUSED & {name for name, _, _ in operations(model)})
    if refused:
        found.append(f"It contains operations that a phone's graphics chip refuses: {', '.join(refused)}.")
    large = sum(tensor.shape is not None and len(tensor.shape) > 4 for g in model.subgraphs for tensor in g.tensors)
    if large:
        found.append(f"It contains {large} tables with more than four dimensions, which graphics chips refuse.")
    most = max((points_at_once(model, *operation) for operation in operations(model)), default=0)
    if most > MOST_POINTS_AT_ONCE:
        found.append(f"It adds up {most} points of the picture at once, which is too coarse with the 16 bits of a graphics chip.")
    for name, operation, _ in operations(model):
        options = operation.builtinOptions
        if name.startswith("RESIZE_") and options.alignCorners and options.halfPixelCenters:
            found.append("It enlarges with aligned corners and half pixels together, which graphics chips refuse.")
            break
    return found


def run(path, picture):
    """Runs the file on this computer. Gives the first output, and why a phone would not take the file, or None."""
    runner = Interpreter(model_path=path, num_threads=8)
    runner.allocate_tensors()
    runner.set_tensor(runner.get_input_details()[0]["index"], picture)
    runner.invoke()
    result = runner.get_tensor(runner.get_output_details()[0]["index"])
    model = read(path)
    counts = collections.Counter(name for name, _, _ in operations(model))
    print("Operations:", ", ".join(f"{name} {count}" for name, count in sorted(counts.items())))
    return result, " ".join(problems(model)) or None
