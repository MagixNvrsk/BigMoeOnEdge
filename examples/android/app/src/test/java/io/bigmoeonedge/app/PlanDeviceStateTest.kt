package io.bigmoeonedge.app

import io.bigmoeonedge.app.engine.planDeviceStateKey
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
    fun unknownStateUsesExplicitFallback() {
        assertEquals("plan.device.state.unknown", planDeviceStateKey(""))
        assertEquals("plan.device.state.unknown", planDeviceStateKey("future_state"))
    }
}
