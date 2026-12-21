package io.bigmoeonedge.app

import io.bigmoeonedge.app.engine.planDeviceStateKey
import io.bigmoeonedge.app.engine.planDeviceWhyKey
import org.junit.Assert.assertEquals
import org.junit.Test

class PlanDeviceStateTest {
    @Test
    fun mapsPlannerEvidenceStates() {
        assertEquals("plan.device.state.cpuSelected", planDeviceStateKey("cpu_selected"))
        assertEquals("plan.device.state.cpuReference", planDeviceStateKey("cpu_reference"))
        assertEquals("plan.device.state.selected", planDeviceStateKey("selected"))
        assertEquals("plan.device.state.detected", planDeviceStateKey("detected"))
        assertEquals("plan.device.state.probeFailed", planDeviceStateKey("probe_failed"))
        assertEquals("plan.device.state.resultsMismatch", planDeviceStateKey("results_mismatch"))
    }

    @Test
    fun mapsPlannerExclusionReasons() {
        assertEquals("plan.device.why.memoryLimited", planDeviceWhyKey("device_memory_limited"))
        assertEquals("plan.device.why.speedUnmeasured", planDeviceWhyKey("device_speed_unmeasured"))
        assertEquals("plan.device.why.formatUnsupported", planDeviceWhyKey("device_format_unsupported"))
        assertEquals("plan.device.why.layoutIncompatible", planDeviceWhyKey("device_layout_incompatible"))
        assertEquals("plan.device.why.cacheUnsupported", planDeviceWhyKey("device_cache_unsupported"))
        assertEquals("plan.device.why.modelLoadFailed", planDeviceWhyKey("device_model_load_failed"))
        assertEquals("plan.device.why.resultsMismatch", planDeviceWhyKey("device_results_mismatch"))
        assertEquals("plan.device.why.resultsUnverified", planDeviceWhyKey("device_results_unverified"))
        assertEquals("plan.device.why.probeFailed", planDeviceWhyKey("device_probe_failed"))
        assertEquals("plan.device.why.operatorSetting", planDeviceWhyKey("device_operator_setting"))
    }

    @Test
    fun unknownReasonUsesExplicitFallback() {
        assertEquals("plan.device.why.unknown", planDeviceWhyKey("future_reason"))
    }

    @Test
    fun unknownStateUsesExplicitFallback() {
        assertEquals("plan.device.state.unknown", planDeviceStateKey(""))
        assertEquals("plan.device.state.unknown", planDeviceStateKey("future_state"))
    }
}
