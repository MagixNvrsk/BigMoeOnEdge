package io.bigmoeonedge.app

import io.bigmoeonedge.app.engine.planDeviceUseHintKeys
import org.junit.Assert.assertEquals
import org.junit.Test

class PlanDeviceUseHintTest {
    @Test
    fun explainsOnlyKnownInferencePhasesInInputOrder() {
        assertEquals(
            listOf(
                "plan.device.use.detail.layers",
                "plan.device.use.detail.prompt",
                "plan.device.use.detail.tokens",
            ),
            planDeviceUseHintKeys(listOf("layers", "prompt", "tokens")),
        )
    }

    @Test
    fun ignoresUnknownAndDuplicatePhaseCodes() {
        assertEquals(
            listOf("plan.device.use.detail.prompt", "plan.device.use.detail.layers"),
            planDeviceUseHintKeys(listOf("prompt", "private-device-phase", "prompt", "layers")),
        )
        assertEquals(emptyList<String>(), planDeviceUseHintKeys(listOf("unknown")))
    }
}
