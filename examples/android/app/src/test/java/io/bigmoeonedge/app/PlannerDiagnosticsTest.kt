package io.bigmoeonedge.app

import io.bigmoeonedge.app.data.plannerBackendCode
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
    fun dropsDeviceNamesAndUnknownBackendStrings() {
        assertEquals("other", plannerBackendCode("CUDA device 0: private adapter name"))
        assertEquals("other", plannerBackendCode("vendor-driver-42"))
        assertEquals("other", plannerBackendCode(""))
    }
}
