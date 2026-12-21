package io.bigmoeonedge.app

import io.bigmoeonedge.app.engine.planDeviceKindKey
import org.junit.Assert.assertEquals
import org.junit.Test

class PlanDeviceKindTest {
    @Test
    fun mapsKnownDeviceKinds() {
        assertEquals("plan.device.kind.cpu", planDeviceKindKey("cpu"))
        assertEquals("plan.device.kind.card", planDeviceKindKey("card"))
        assertEquals("plan.device.kind.shared", planDeviceKindKey("shared"))
    }

    @Test
    fun unknownKindUsesExplicitFallback() {
        assertEquals("plan.device.kind.unknown", planDeviceKindKey(""))
        assertEquals("plan.device.kind.unknown", planDeviceKindKey("vendor-kind"))
    }
}
