# Copyright 2020-2026 Intel Corporation
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
# http://www.apache.org/licenses/LICENSE-2.0
#
# Portions of this file are derived from PyTorch
# Copyright (c) Meta Platforms, Inc. and affiliates.
# SPDX-License-Identifier: BSD-3-Clause

# Owner(s): ["module: intel"]

import math
import inspect
import random
import tempfile
import unittest
import warnings
from itertools import combinations, combinations_with_replacement, permutations, product
from typing import Any

import numpy as np
import torch
from torch.testing import make_tensor
from torch.testing._internal.common_device_type import (
    deviceCountAtLeast,
    dtypes,
    dtypesIfCPU,
    dtypesIfCUDA,
    dtypesIfXPU,
    expectedFailureMeta,
    instantiate_device_type_tests,
    largeTensorTest,
    onlyCPU,
    onlyOn,
    onlyNativeDeviceTypes,
    onlyXPU,
    precisionOverride,
    skipCPUIf,
    skipMeta,
)
from torch.testing._internal.common_dtype import (
    all_types_and,
    all_types_and_complex,
    all_types_and_complex_and,
    complex_types,
    float_to_corresponding_complex_type_map,
    floating_and_complex_types,
    floating_and_complex_types_and,
    floating_types,
    get_all_dtypes,
    integral_types,
    integral_types_and,
)
from torch.testing._internal.common_utils import (
    IS_FBCODE,
    IS_JETSON,
    IS_MACOS,
    IS_PPC,
    IS_SANDCASTLE,
    IS_WINDOWS,
    TEST_SCIPY,
    TEST_WITH_ROCM,
    TestCase,
    do_test_empty_full,
    numpy_to_torch_dtype_dict,
    parametrize,
    run_tests,
    set_default_dtype,
    set_default_tensor_type,
    skipIfTorchDynamo,
    slowTest,
    suppress_warnings,
    torch_to_numpy_dtype_dict,
)
from torch.utils.dlpack import to_dlpack

try:
    from xpu_test_utils import XPUImportCtx
except Exception:
    from .xpu_test_utils import XPUImportCtx

with XPUImportCtx(False):
    from test_tensor_creation_ops import (
        TestAsArray,
        TestBufferProtocol,
        TestLikeTensorCreation,
        TestRandomTensorCreation,
        TestTensorCreation,
        get_another_device,
        identity,
        may_require_grad,
        to_numpy,
    )

LINSPACE_LOGSPACE_EXTRA_EPS = 1e-5

@onlyNativeDeviceTypes
@unittest.skipIf(
    IS_PPC,
    "Test is broken on PowerPC, see https://github.com/pytorch/pytorch/issues/39671",
)
@dtypes(torch.bool, torch.uint8, torch.int8, torch.int16, torch.int32, torch.int64)
def _test_float_to_int_conversion_finite(self, device, dtype):
    min = torch.finfo(torch.float).min
    max = torch.finfo(torch.float).max

    # Note: CUDA max float -> integer conversion is divergent on some dtypes
    vals = (min, -2, -1.5, -.5, 0, .5, 1.5, 2, max)
    refs = None
    if self.device_type in ("cuda", "xpu"):
        if torch.version.hip or torch.version.xpu:
            # HIP min float -> int64 conversion is divergent
            # XPU min float -> int8 conversion is divergent
            # XPU min float -> int16 conversion is divergent
            vals = (-2, -1.5, -.5, 0, .5, 1.5, 2)
        else:
            vals = (min, -2, -1.5, -.5, 0, .5, 1.5, 2)
    elif dtype == torch.uint8:
        # Note: CPU max float -> uint8 conversion is divergent
        vals = (min, -2, -1.5, -.5, 0, .5, 1.5, 2)
        # Note: numpy -2.0 or -1.5 -> uint8 conversion is undefined
        #       see https://github.com/pytorch/pytorch/issues/97794
        refs = (0, 254, 255, 0, 0, 0, 1, 2)

    self._float_to_int_conversion_helper(vals, device, dtype, refs)

TestTensorCreation.test_float_to_int_conversion_finite = _test_float_to_int_conversion_finite

@onlyNativeDeviceTypes
def _test_empty_full(self, device):
    torch_device = torch.device(device)
    device_type = torch_device.type

    dtypes = get_all_dtypes(
        include_half=False, include_bfloat16=False, include_complex32=True
    )
    if device_type == "cpu":
        do_test_empty_full(self, dtypes, torch.strided, torch_device)
    if device_type in ("cuda", "xpu"):
        do_test_empty_full(self, dtypes, torch.strided, None)
        do_test_empty_full(self, dtypes, torch.strided, torch_device)

TestTensorCreation.test_empty_full = _test_empty_full

# Removed onlyCPU + added XPU if branches
def _test_as_tensor(self, device):
    # from python data
    x = [[0, 1], [2, 3]]
    self.assertEqual(torch.tensor(x), torch.as_tensor(x))
    self.assertEqual(torch.tensor(x, dtype=torch.float32), torch.as_tensor(x, dtype=torch.float32))

    # python data with heterogeneous types
    z = [0, 'torch']
    with self.assertRaisesRegex(TypeError, "invalid data type"):
        torch.tensor(z)
        torch.as_tensor(z)

    # python data with self-referential lists
    z = [0]
    z += [z]
    with self.assertRaisesRegex(TypeError, "self-referential lists are incompatible"):
        torch.tensor(z)
        torch.as_tensor(z)

    z = [[1, 2], z]
    with self.assertRaisesRegex(TypeError, "self-referential lists are incompatible"):
        torch.tensor(z)
        torch.as_tensor(z)

    # from tensor (doesn't copy unless type is different)
    y = torch.tensor(x)
    self.assertIs(y, torch.as_tensor(y))
    self.assertIsNot(y, torch.as_tensor(y, dtype=torch.float32))
    if torch.cuda.is_available():
        self.assertIsNot(y, torch.as_tensor(y, device='cuda'))
        y_cuda = y.to('cuda')
        self.assertIs(y_cuda, torch.as_tensor(y_cuda))
        self.assertIs(y_cuda, torch.as_tensor(y_cuda, device='cuda'))

    if torch.xpu.is_available():
        self.assertIsNot(y, torch.as_tensor(y, device="xpu"))
        y_xpu = y.to("xpu")
        self.assertIs(y_xpu, torch.as_tensor(y_xpu))
        self.assertIs(y_xpu, torch.as_tensor(y_xpu, device="xpu"))

    # doesn't copy
    for dtype in [np.float64, np.int64, np.int8, np.uint8]:
        n = np.random.rand(5, 6).astype(dtype)
        n_astensor = torch.as_tensor(n)
        self.assertEqual(torch.tensor(n), n_astensor)
        n_astensor[0][0] = 25.7
        self.assertEqual(torch.tensor(n), n_astensor)

    # changing dtype causes copy
    n = np.random.rand(5, 6).astype(np.float32)
    n_astensor = torch.as_tensor(n, dtype=torch.float64)
    self.assertEqual(torch.tensor(n, dtype=torch.float64), n_astensor)
    n_astensor[0][1] = 250.8
    self.assertNotEqual(torch.tensor(n, dtype=torch.float64), n_astensor)

    # changing device causes copy
    if torch.cuda.is_available():
        n = np.random.randn(5, 6)
        n_astensor = torch.as_tensor(n, device='cuda')
        self.assertEqual(torch.tensor(n, device='cuda'), n_astensor)
        n_astensor[0][2] = 250.9
        self.assertNotEqual(torch.tensor(n, device='cuda'), n_astensor)

    if torch.xpu.is_available():
        n = np.random.randn(5, 6)
        n_astensor = torch.as_tensor(n, device="xpu")
        self.assertEqual(torch.tensor(n, device="xpu"), n_astensor)
        n_astensor[0][2] = 250.9
        self.assertNotEqual(torch.tensor(n, device="xpu"), n_astensor)

TestTensorCreation.test_as_tensor = _test_as_tensor

@expectedFailureMeta
@onlyNativeDeviceTypes
def _test_tensor_ctor_device_inference(self, device):
    torch_device = torch.device(device)
    values = torch.tensor((1, 2, 3), device=device)

    # Tests tensor and as_tensor
    # Note: warnings are suppressed (suppresses warnings)
    for op in (torch.tensor, torch.as_tensor):
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            self.assertEqual(op(values).device, torch_device)
            self.assertEqual(op(values, dtype=torch.float64).device, torch_device)

            if self.device_type == "cuda":
                with torch.cuda.device(device):
                    self.assertEqual(op(values.cpu()).device, torch.device("cpu"))

            if self.device_type == "xpu":
                with torch.xpu.device(device):
                    self.assertEqual(op(values.cpu()).device, torch.device("cpu"))

    # Tests sparse ctor
    indices = torch.tensor([[0, 1, 1], [2, 0, 1], [2, 1, 0]], device=device)
    sparse_size = (3, 3, 3)

    sparse_default = torch.sparse_coo_tensor(indices, values, sparse_size)
    self.assertEqual(sparse_default.device, torch_device)

    sparse_with_dtype = torch.sparse_coo_tensor(
        indices, values, sparse_size, dtype=torch.float64
    )
    self.assertEqual(sparse_with_dtype.device, torch_device)

    if self.device_type == "cuda":
        with torch.cuda.device(device):
            sparse_with_dtype = torch.sparse_coo_tensor(
                indices.cpu(), values.cpu(), sparse_size, dtype=torch.float64
            )
            self.assertEqual(sparse_with_dtype.device, torch.device("cpu"))

    if self.device_type == "xpu":
        with torch.xpu.device(device):
            sparse_with_dtype = torch.sparse_coo_tensor(
                indices.cpu(), values.cpu(), sparse_size, dtype=torch.float64
            )
            self.assertEqual(sparse_with_dtype.device, torch.device("cpu"))

TestTensorCreation.test_tensor_ctor_device_inference = _test_tensor_ctor_device_inference


@onlyOn(["cuda", "xpu"])
@unittest.skipIf(IS_FBCODE or IS_SANDCASTLE, "Produces inconsistent errors when run in fbcode.")
def _test_randperm_device_compatibility(self, device):
    device_type = torch.device(device).type
    gpu_gen = torch.Generator(device=device_type)
    cpu_gen = torch.Generator(device="cpu")

    # n=0 is a special case that we don't need to use generator, thus no error even if
    # device and generator don't match
    torch.randperm(0, device=f"{device_type}:0", generator=torch.Generator(device=f"{device_type}:0"))
    if getattr(torch, device_type).device_count() > 1:
        torch.randperm(0, device=f"{device_type}:1", generator=torch.Generator(device=f"{device_type}:0"))
    torch.randperm(0, device=device_type, generator=torch.Generator(device="cpu"))
    torch.randperm(0, device="cpu", generator=torch.Generator(device=device_type))

    for n in (1, 3, 100, 30000):
        torch.randperm(n, device=device_type, generator=torch.Generator(device=f"{device_type}:0"))
        torch.randperm(n, device=f"{device_type}:0", generator=torch.Generator(device=device_type))
        # For gpu:0 to match gpu:1, we are making consistent device type matching
        # behavior just like torch.randint. Longer term, generator should ignore
        # device ordinal, since it's not used anyway.
        torch.randint(low=0, high=n + 1, size=(1,), device=f"{device_type}:0", generator=torch.Generator(device=f"{device_type}:1"))
        torch.randperm(n, device=f"{device_type}:0", generator=torch.Generator(device=f"{device_type}:1"))
        if getattr(torch, device_type).device_count() > 1:
            torch.randint(low=0, high=n + 1, size=(1,), device=f"{device_type}:1", generator=torch.Generator(device=f"{device_type}:0"))
            torch.randperm(n, device=f"{device_type}:1", generator=torch.Generator(device=f"{device_type}:0"))

        regex = "Expected a .* device type for generator but found .*"
        gpu_t = torch.tensor(n, device=device_type)
        self.assertRaisesRegex(RuntimeError, regex, lambda: torch.randperm(n, device=device_type, generator=cpu_gen))
        self.assertRaisesRegex(RuntimeError, regex, lambda: torch.randperm(n, device=device_type, generator=cpu_gen, out=gpu_t))
        cpu_t = torch.tensor(n, device="cpu")
        self.assertRaisesRegex(RuntimeError, regex, lambda: torch.randperm(n, device="cpu", generator=gpu_gen))
        self.assertRaisesRegex(RuntimeError, regex, lambda: torch.randperm(n, device="cpu", generator=gpu_gen, out=cpu_t))
        self.assertRaisesRegex(RuntimeError, regex, lambda: torch.randperm(n, generator=gpu_gen))  # implicitly on CPU

TestRandomTensorCreation.test_randperm_device_compatibility = _test_randperm_device_compatibility


# Only added dtypesIfXPU
TestTensorCreation.test_signal_window_functions = dtypesIfXPU(torch.float, torch.double, torch.bfloat16, torch.half, torch.long)(TestTensorCreation.test_signal_window_functions)
TestTensorCreation.test_logspace_device_vs_cpu = dtypesIfXPU(torch.half, torch.float, torch.double)(TestTensorCreation.test_logspace_device_vs_cpu)
TestTensorCreation.test_logspace_base2 = dtypesIfXPU(torch.half, torch.float, torch.double)(TestTensorCreation.test_logspace_base2)
TestTensorCreation.test_logspace_special_steps = dtypesIfXPU(torch.half, torch.float, torch.double)(TestTensorCreation.test_logspace_special_steps)
TestTensorCreation.test_logspace = dtypesIfXPU(*all_types_and(torch.half, torch.bfloat16))(TestTensorCreation.test_logspace)
TestRandomTensorCreation.test_uniform_from_to = dtypesIfXPU(torch.float, torch.double, torch.half, torch.bfloat16)(TestRandomTensorCreation.test_uniform_from_to)


# largeTensorTest
TestRandomTensorCreation.test_randperm_large = largeTensorTest("40GB", "xpu")(TestRandomTensorCreation.test_randperm_large)


@dtypes(*all_types_and_complex_and(torch.half, torch.bool, torch.bfloat16))
@largeTensorTest(
    lambda self, device, dtype: (2**31)
    * torch.tensor([], dtype=dtype).element_size()
)
def _TestLikeTensorCreation_test_zeros_large(self, device, dtype):
    output = torch.zeros(2**31 - 1, device=device, dtype=dtype)
TestLikeTensorCreation.test_zeros_large = _TestLikeTensorCreation_test_zeros_large

@dtypes(*all_types_and_complex_and(torch.half, torch.bool, torch.bfloat16))
@largeTensorTest(
    lambda self, device, dtype: (2**31)
    * torch.tensor([], dtype=dtype).element_size()
)
def _TestLikeTensorCreation_test_ones_large(self, device, dtype):
    output = torch.ones(2**31 - 1, device=device, dtype=dtype)
TestLikeTensorCreation.test_ones_large = _TestLikeTensorCreation_test_ones_large

def _TestAsArray__test_copy_with_cvt(self, cvt, device, dtype, shape=(5, 5), only_with_dtype=False):
    original = make_tensor(shape, dtype=dtype, device=device)

    def check(**kwargs):
        self._check(original, cvt=cvt, is_alias=False, **kwargs)

    if not only_with_dtype:
        check(copy=True)
        check(device=device, copy=True)

    check(requires_grad=False, dtype=dtype, copy=True)
    check(requires_grad=may_require_grad(dtype), dtype=dtype, copy=True)
    check(dtype=dtype, copy=True)
    check(device=device, dtype=dtype, copy=True)

    # Copy is forced because of different device
    if torch.cuda.is_available() or torch.xpu.is_available():
        other = get_another_device(device)
        check(same_device=False, device=other, dtype=dtype)
        check(same_device=False, device=other, dtype=dtype, copy=True)

    # Copy is forced because of different dtype
    if not only_with_dtype:
        for other in all_types_and_complex_and(torch.half, torch.bool, torch.bfloat16):
            if dtype != other:
                check(same_dtype=False, dtype=other)
                check(same_dtype=False, dtype=other, copy=True)
TestAsArray._test_copy_with_cvt = _TestAsArray__test_copy_with_cvt

@dtypes(torch.float32)
def _TestAsArray_test_unsupported_alias(self, device, dtype):
    original = make_tensor((5, 5), dtype=dtype, device=device)

    if torch.cuda.is_available():
        other_device = get_another_device(device)
        with self.assertRaisesRegex(
            ValueError, f"from device '{device}' to '{other_device}'"
        ):
            torch.asarray(original, device=other_device, copy=False)

    if torch.xpu.is_available():
        other_device = get_another_device(device)
        with self.assertRaisesRegex(
            ValueError, f"from device '{device}' to '{other_device}'"
        ):
            torch.asarray(original, device=other_device, copy=False)

    with self.assertRaisesRegex(ValueError, "with dtype '.*' into dtype '.*'"):
        torch.asarray(original, dtype=torch.float64, copy=False)

    with self.assertRaisesRegex(ValueError, "can't alias arbitrary sequence"):
        torch.asarray(original.tolist(), copy=False)
TestAsArray.test_unsupported_alias = _TestAsArray_test_unsupported_alias

@onlyXPU
def _TestAsArray_test_device_without_index(self, device):
    original = torch.arange(5, device="xpu")

    tensor = torch.asarray(original, device="xpu")
    # The storage pointers should be equal
    self.assertEqual(original.data_ptr(), tensor.data_ptr())

    tensor = torch.asarray(original, copy=True, device="xpu")
    # The storage pointers should not be equal
    self.assertNotEqual(original.data_ptr(), tensor.data_ptr())
TestAsArray.test_device_without_index = _TestAsArray_test_device_without_index


def _retarget_onlycuda_to_onlyon(test_method):
    return onlyOn(["cuda", "xpu"])(inspect.unwrap(test_method))


for _cls, _method_names in (
    (
        TestTensorCreation,
        [
            "test_cat_channels_last_large_inputs",
            "test_cat_out_memory_format",
            "test_cat_stack_cross_devices",
            "test_cat",
            "test_new_tensor_device",
            "test_range_factories_64bit_indexing",
        ],
    ),
    (
        TestAsArray,
        [
            "test_copy_from_tensor_mult_devices",
            "test_copy_from_dlpack_mult_devices",
            "test_unsupported_alias_mult_devices",
        ],
    ),
):
    for _method_name in _method_names:
        setattr(
            _cls,
            _method_name,
            _retarget_onlycuda_to_onlyon(getattr(_cls, _method_name)),
        )


# onlyCUDA->onlyOn + dtypesIfXPU
TestTensorCreation.test_device_rounding = dtypesIfXPU(torch.half, torch.float, torch.double)(_retarget_onlycuda_to_onlyon(TestTensorCreation.test_device_rounding))


instantiate_device_type_tests(
    TestTensorCreation, globals(), only_for="xpu", allow_xpu=True
)
instantiate_device_type_tests(
    TestRandomTensorCreation, globals(), only_for="xpu", allow_xpu=True
)
instantiate_device_type_tests(
    TestLikeTensorCreation, globals(), only_for="xpu", allow_xpu=True
)
instantiate_device_type_tests(
    TestBufferProtocol, globals(), only_for="cpu", allow_xpu=True
)
instantiate_device_type_tests(TestAsArray, globals(), only_for="xpu", allow_xpu=True)

if __name__ == "__main__":
    TestCase._default_dtype_check_enabled = True
    run_tests()
