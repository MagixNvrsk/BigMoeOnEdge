package io.bigmoeonedge.app

import io.bigmoeonedge.app.engine.planMemoryPoolHintKey
import org.junit.Assert.assertEquals
import org.junit.Test

class PlanMemoryPoolHintTest {
    @Test
    fun distinguishesHostRamBudgetFromDevicePoolBudget() {
        assertEquals("plan.android.memoryHint.host", planMemoryPoolHintKey("host"))
        assertEquals("plan.android.memoryHint.device", planMemoryPoolHintKey("cuda0"))
        assertEquals("plan.android.memoryHint.device", planMemoryPoolHintKey("vulkan"))
    }
}
