package io.bigmoeonedge.app

import io.bigmoeonedge.app.data.plannerBackendCode
import io.bigmoeonedge.app.data.plannerReasonCode
import io.bigmoeonedge.app.data.plannerUseCode
import org.junit.Assert.assertEquals
import org.junit.Test

class PlannerDiagnosticsTest {
    @Test
    fun keepsOnlyKnownBackendLabels() {
        assertEquals("cpu", plannerBackendCode("CPU"))
        assertEquals("cuda", plannerBackendCode("CUDA"))
        assertEquals("vulkan", plannerBackendCode("Vulkan"))
        assertEquals("metal", plannerBackendCode("Metal"))
        assertEquals("opencl", plannerBackendCode("OpenCL"))
    }

    @Test
    fun keepsOnlyStablePlannerReasonCodes() {
        assertEquals("refused", plannerReasonCode("refused"))
        assertEquals("unusable_probe", plannerReasonCode("unusable_probe"))
        assertEquals("armed_for_prompt", plannerReasonCode("armed_for_prompt"))
        assertEquals("other", plannerReasonCode("refused: adapter NVIDIA GeForce XYZ"))
        assertEquals("other", plannerReasonCode(""))
    }

    @Test
    fun keepsOnlyStableInferencePhaseLabels() {
        assertEquals("layers", plannerUseCode("layers"))
        assertEquals("prompt", plannerUseCode("prompt"))
        assertEquals("tokens", plannerUseCode("tokens"))
        assertEquals("other", plannerUseCode("private-device-name"))
    }

    @Test
    fun dropsDeviceNamesAndUnknownBackendStrings() {
        assertEquals("other", plannerBackendCode("CUDA device 0: private adapter name"))
        assertEquals("other", plannerBackendCode("vendor-driver-42"))
        assertEquals("other", plannerBackendCode(""))
    }
}
