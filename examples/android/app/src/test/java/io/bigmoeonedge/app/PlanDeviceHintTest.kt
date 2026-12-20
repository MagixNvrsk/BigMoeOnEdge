package io.bigmoeonedge.app

import io.bigmoeonedge.app.engine.planDeviceWhyKey
import org.junit.Assert.assertEquals
import org.junit.Test

class PlanDeviceHintTest {
    @Test
    fun mapsStablePlannerReasonsToLocalizedKeys() {
        assertEquals("plan.device.why.host", planDeviceWhyKey("host"))
        assertEquals("plan.device.why.wholeModel", planDeviceWhyKey("whole_model"))
        assertEquals("plan.device.why.unusableProbe", planDeviceWhyKey("unusable_probe"))
        assertEquals("plan.device.why.unusableReason", planDeviceWhyKey("unusable_reason"))
        assertEquals("plan.device.why.promptSameResults", planDeviceWhyKey("prompt_same_results"))
        assertEquals("plan.device.why.layersAndPrompt", planDeviceWhyKey("layers_and_prompt"))
        assertEquals("plan.device.why.layers", planDeviceWhyKey("layers"))
        assertEquals("plan.device.why.refused", planDeviceWhyKey("refused"))
        assertEquals("plan.device.why.notMeasured", planDeviceWhyKey("not_measured"))
        assertEquals("plan.device.why.promptFollowsLayers", planDeviceWhyKey("prompt_follows_layers"))
        assertEquals("plan.device.why.armedForPrompt", planDeviceWhyKey("armed_for_prompt"))
    }

    @Test
    fun unknownAndEmptyReasonsUseSafeFallback() {
        assertEquals("plan.device.why.unknown", planDeviceWhyKey("vendor-private-reason"))
        assertEquals("plan.device.why.unknown", planDeviceWhyKey(""))
    }
}
