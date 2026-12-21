package io.bigmoeonedge.app

import io.bigmoeonedge.app.engine.planDeviceStateKey
import io.bigmoeonedge.app.engine.planDeviceWhyKey
import io.bigmoeonedge.app.engine.PlanResult
import org.json.JSONObject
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
        assertEquals("plan.device.why.prefillMemoryLimited", planDeviceWhyKey("prefill_memory_limited"))
        assertEquals("plan.device.why.prefillCachePriority", planDeviceWhyKey("prefill_cache_priority"))
        assertEquals("plan.device.why.prefillMemoryTradeoff", planDeviceWhyKey("prefill_memory_tradeoff"))
        assertEquals("plan.device.why.prefillCacheConflict", planDeviceWhyKey("prefill_cache_conflict"))
        assertEquals("plan.device.why.prefillDisabledBySetting", planDeviceWhyKey("prefill_disabled_by_setting"))
        assertEquals("plan.device.why.cacheMemoryLimited", planDeviceWhyKey("device_cache_memory_limited"))
        assertEquals("plan.device.why.cacheTooSmall", planDeviceWhyKey("device_cache_too_small"))
        assertEquals("plan.device.why.cacheLoadFailed", planDeviceWhyKey("device_cache_load_failed"))
        assertEquals("plan.device.why.cacheNotFaster", planDeviceWhyKey("device_cache_not_faster"))
        assertEquals("plan.device.why.cacheHostPreferred", planDeviceWhyKey("device_cache_host_preferred"))
        assertEquals("plan.device.why.cacheExistingPlanPreferred", planDeviceWhyKey("device_cache_existing_plan_preferred"))
    }

    @Test
    fun readsExactLayerSplitFromPlanApi() {
        val plan = PlanResult.of(
            JSONObject("""{"devices":[{"name":"GPU0","layer_count":8,"layer_count_known":true},{"name":"GPU1","layer_count":0,"layer_count_known":true},{"name":"GPU2"}]}""")
        )
        assertEquals(8, plan.devices[0].layerCount)
        assertEquals(true, plan.devices[0].layerCountKnown)
        assertEquals(0, plan.devices[1].layerCount)
        assertEquals(true, plan.devices[1].layerCountKnown)
        assertEquals(false, plan.devices[2].layerCountKnown)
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
