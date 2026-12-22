package io.bigmoeonedge.app

import io.bigmoeonedge.app.engine.DraftMemoryInfo
import io.bigmoeonedge.app.engine.ServerInfo
import io.bigmoeonedge.app.text.Words
import org.json.JSONObject
import org.junit.Assert.assertEquals
import org.junit.Assert.assertFalse
import org.junit.Assert.assertNotNull
import org.junit.Assert.assertNull
import org.junit.Assert.assertTrue
import org.junit.Test

class DraftMemoryInfoTest {
    @Test
    fun parsesExpectedNoAllocCapacityAndPerDeviceSchedulerTelemetry() {
        val info = DraftMemoryInfo.of(JSONObject("""
            {
              "available": true,
              "input_available": true,
              "scheduler_compute_source": "expected_no_alloc",
              "scheduler_reallocations_same_size": 3,
              "scheduler_reallocations_changed_size": 2,
              "devices": [{
                "device": "GPU0",
                "kv_state_bytes": 1024,
                "compute_bytes": 2048,
                "input_bytes": 512,
                "kv_state_available": true,
                "compute_available": true,
                "input_available": true,
                "input_kind": "dedicated_buffer",
                "scheduler_compute_peak_bytes": 4096,
                "scheduler_capacity_changes": 2,
                "scheduler_compute_available": true,
                "scheduler_capacity_changed": true
              }]
            }
        """.trimIndent()))

        assertNotNull(info)
        assertEquals("expected_no_alloc", info!!.schedulerComputeSource)
        assertEquals(3L, info.schedulerReallocationsSameSize)
        assertEquals(2L, info.schedulerReallocationsChangedSize)
        assertEquals(1, info.devices.size)
        val device = info.devices.single()
        assertEquals("GPU0", device.device)
        assertEquals(4096L, device.schedulerComputePeakBytes)
        assertEquals(2L, device.schedulerCapacityChanges)
        assertTrue(device.schedulerComputeAvailable)
        assertTrue(device.schedulerCapacityChanged)
    }

    @Test
    fun parsesAllocatorBackedCapacitySource() {
        val info = DraftMemoryInfo.of(JSONObject("""
            {
              "available": true,
              "input_available": false,
              "scheduler_compute_source": "allocated_buffers",
              "devices": []
            }
        """.trimIndent()))

        assertNotNull(info)
        assertEquals("allocated_buffers", info!!.schedulerComputeSource)
        assertTrue(info.available)
        assertFalse(info.inputAvailable)
        assertTrue(info.devices.isEmpty())
    }

    @Test
    fun oldServerPayloadDefaultsNewTelemetryWithoutLosingExistingFields() {
        val info = DraftMemoryInfo.of(JSONObject("""
            {
              "available": true,
              "input_available": true,
              "devices": [{
                "device": "CPU",
                "kv_state_bytes": 100,
                "compute_bytes": 200,
                "input_bytes": 300,
                "kv_state_available": true,
                "compute_available": true,
                "input_available": true,
                "input_kind": "host_rows"
              }]
            }
        """.trimIndent()))

        assertNotNull(info)
        assertTrue(info!!.available)
        assertTrue(info.inputAvailable)
        assertEquals("unavailable", info.schedulerComputeSource)
        assertNull(info.schedulerReallocationsSameSize)
        assertNull(info.schedulerReallocationsChangedSize)
        val device = info.devices.single()
        assertEquals(100L, device.kvStateBytes)
        assertEquals(200L, device.computeBytes)
        assertEquals(300L, device.inputBytes)
        assertEquals("host_rows", device.inputKind)
        assertEquals(0L, device.schedulerComputePeakBytes)
        assertEquals(0L, device.schedulerCapacityChanges)
        assertFalse(device.schedulerComputeAvailable)
        assertFalse(device.schedulerCapacityChanged)
    }

    @Test
    fun parsesModelWeightAccountingAndUnknownAllocations() {
        val info = DraftMemoryInfo.of(JSONObject("""
            {
              "available": true,
              "model_source_bytes": 3072,
              "model_total_bytes": 3072,
              "model_unclassified_bytes": 25,
              "model_bytes_consistent": true,
              "devices": []
            }
        """.trimIndent()))

        assertNotNull(info)
        assertEquals(3072L, info!!.modelSourceBytes)
        assertEquals(3072L, info.modelTotalBytes)
        assertEquals(25L, info.modelUnclassifiedBytes)
        assertEquals(true, info.modelBytesConsistent)
    }

    @Test
    fun preservesAnExplicitInconsistentAccountingResult() {
        val info = DraftMemoryInfo.of(JSONObject("""
            {
              "available": true,
              "model_source_bytes": 4096,
              "model_total_bytes": 3072,
              "model_unclassified_bytes": 0,
              "model_bytes_consistent": false
            }
        """.trimIndent()))

        assertNotNull(info)
        assertEquals(4096L, info!!.modelSourceBytes)
        assertEquals(3072L, info.modelTotalBytes)
        assertEquals(0L, info.modelUnclassifiedBytes)
        assertEquals(false, info.modelBytesConsistent)
    }

    @Test
    fun partialAndNullModelAccountingFieldsRemainIndependentlyUnavailable() {
        val info = DraftMemoryInfo.of(JSONObject("""
            {
              "available": true,
              "model_source_bytes": 2048,
              "model_total_bytes": null,
              "model_unclassified_bytes": 12
            }
        """.trimIndent()))

        assertNotNull(info)
        assertEquals(2048L, info!!.modelSourceBytes)
        assertNull(info.modelTotalBytes)
        assertEquals(12L, info.modelUnclassifiedBytes)
        assertNull(info.modelBytesConsistent)
    }

    @Test
    fun malformedJsonTypesDoNotBecomeFalseZeroMeasurements() {
        val info = DraftMemoryInfo.of(JSONObject("""
            {
              "available": true,
              "model_source_bytes": "2048",
              "model_total_bytes": -7,
              "model_unclassified_bytes": 12.5,
              "model_bytes_consistent": "false"
            }
        """.trimIndent()))

        assertNotNull(info)
        assertNull(info!!.modelSourceBytes)
        assertNull(info.modelTotalBytes)
        assertNull(info.modelUnclassifiedBytes)
        assertNull(info.modelBytesConsistent)
    }

    @Test
    fun oversizedBigIntegerModelAccountingRemainsUnavailable() {
        val payload = JSONObject()
            .put("available", true)
            .put("model_source_bytes", java.math.BigInteger("18446744073709551617"))
            .put("devices", emptyList<Any>())
        val info = DraftMemoryInfo.of(payload)

        assertNotNull(info)
        assertNull(info!!.modelSourceBytes)
    }

    @Test
    fun serverInfoParsesModelAccountingThroughTheActualNestedResponse() {
        val info = ServerInfo.of(JSONObject("""
            {
              "version": "new",
              "state": "ready",
              "draft_memory": {
                "available": true,
                "model_source_bytes": 8192,
                "model_total_bytes": 8192,
                "model_unclassified_bytes": 0,
                "model_bytes_consistent": true,
                "devices": []
              }
            }
        """.trimIndent()))

        assertNotNull(info.draftMemory)
        assertEquals(8192L, info.draftMemory!!.modelSourceBytes)
        assertEquals(8192L, info.draftMemory.modelTotalBytes)
        assertEquals(0L, info.draftMemory.modelUnclassifiedBytes)
        assertEquals(true, info.draftMemory.modelBytesConsistent)
    }

    @Test
    fun olderServerKeepsModelWeightAccountingUnavailableRatherThanZero() {
        val info = DraftMemoryInfo.of(JSONObject("""
            { "available": true, "devices": [] }
        """.trimIndent()))

        assertNotNull(info)
        assertNull(info!!.modelSourceBytes)
        assertNull(info.modelTotalBytes)
        assertNull(info.modelUnclassifiedBytes)
        assertNull(info.modelBytesConsistent)
    }

    @Test
    fun unclassifiedAllocationWarningIsLocalizedAndKeepsItsSizePlaceholder() {
        try {
            Words.setLocale("en")
            assertEquals(
                "Unclassified model allocations (review): 25 B",
                Words.t("draft.memory.modelUnclassified.warning", "size" to "25 B"),
            )

            Words.setLocale("ru")
            assertEquals(
                "Нераспределённые выделения памяти модели (требуют проверки): 25 B",
                Words.t("draft.memory.modelUnclassified.warning", "size" to "25 B"),
            )
        } finally {
            Words.setLocale("en")
        }
    }

    @Test
    fun serverInfoAcceptsOlderResponsesWithoutDraftMemoryObject() {
        val info = ServerInfo.of(JSONObject("""{"version":"old","state":"empty"}"""))
        assertEquals("old", info.version)
        assertNull(info.draftMemory)
    }
    @Test
    fun invalidPerDeviceMeasurementsAndAvailabilityFlagsRemainUnavailable() {
        val info = DraftMemoryInfo.of(JSONObject("""
            {
              "available": true,
              "input_available": "true",
              "scheduler_compute_source": 7,
              "scheduler_reallocations_same_size": "4",
              "scheduler_reallocations_changed_size": -1,
              "devices": [{
                "device": "GPU0",
                "kv_state_bytes": "1024",
                "compute_bytes": 12.5,
                "input_bytes": -3,
                "kv_state_available": true,
                "compute_available": true,
                "input_available": true,
                "input_kind": 42,
                "scheduler_compute_peak_bytes": "4096",
                "scheduler_capacity_changes": 2,
                "scheduler_compute_available": true,
                "scheduler_capacity_changed": "true"
              }]
            }
        """.trimIndent()))

        assertNotNull(info)
        assertTrue(info!!.available)
        assertFalse(info.inputAvailable)
        assertEquals("unavailable", info.schedulerComputeSource)
        assertNull(info.schedulerReallocationsSameSize)
        assertNull(info.schedulerReallocationsChangedSize)
        val device = info.devices.single()
        assertEquals("GPU0", device.device)
        assertEquals(0L, device.kvStateBytes)
        assertFalse(device.kvStateAvailable)
        assertEquals(0L, device.computeBytes)
        assertFalse(device.computeAvailable)
        assertEquals(0L, device.inputBytes)
        assertFalse(device.inputAvailable)
        assertEquals("unavailable", device.inputKind)
        assertEquals(0L, device.schedulerComputePeakBytes)
        assertFalse(device.schedulerComputeAvailable)
        assertFalse(device.schedulerCapacityChanged)
    }

    @Test
    fun availableFlagsDoNotValidateMissingOrNullByteMeasurements() {
        val info = DraftMemoryInfo.of(JSONObject("""
            {
              "available": true,
              "devices": [{
                "device": "GPU0",
                "kv_state_bytes": null,
                "compute_bytes": 0,
                "input_bytes": 0,
                "kv_state_available": true,
                "compute_available": true,
                "input_available": true,
                "scheduler_compute_peak_bytes": 0,
                "scheduler_capacity_changes": null,
                "scheduler_compute_available": true
              }]
            }
        """.trimIndent()))

        assertNotNull(info)
        val device = info!!.devices.single()
        assertFalse(device.kvStateAvailable)
        assertTrue(device.computeAvailable)
        assertEquals(0L, device.computeBytes)
        assertTrue(device.inputAvailable)
        assertEquals(0L, device.inputBytes)
        assertFalse(device.schedulerComputeAvailable)
    }

    @Test
    fun validExplicitZeroMeasurementsRemainAvailable() {
        val info = DraftMemoryInfo.of(JSONObject("""
            {
              "available": true,
              "input_available": true,
              "scheduler_reallocations_same_size": 0,
              "scheduler_reallocations_changed_size": 0,
              "devices": [{
                "device": "GPU0",
                "kv_state_bytes": 0,
                "compute_bytes": 0,
                "input_bytes": 0,
                "kv_state_available": true,
                "compute_available": true,
                "input_available": true,
                "input_kind": "dedicated_buffer",
                "scheduler_compute_peak_bytes": 0,
                "scheduler_capacity_changes": 0,
                "scheduler_compute_available": true
              }]
            }
        """.trimIndent()))

        assertNotNull(info)
        assertEquals(0L, info!!.schedulerReallocationsSameSize)
        assertEquals(0L, info.schedulerReallocationsChangedSize)
        val device = info.devices.single()
        assertTrue(device.kvStateAvailable)
        assertTrue(device.computeAvailable)
        assertTrue(device.inputAvailable)
        assertTrue(device.schedulerComputeAvailable)
        assertEquals(0L, device.kvStateBytes)
        assertEquals(0L, device.computeBytes)
        assertEquals(0L, device.inputBytes)
        assertEquals(0L, device.schedulerComputePeakBytes)
        assertEquals(0L, device.schedulerCapacityChanges)
    }

    @Test
    fun schedulerCountersRemainUnavailableWhenMissingOrNull() {
        val info = DraftMemoryInfo.of(JSONObject("""
            {
              "available": true,
              "scheduler_reallocations_same_size": null,
              "scheduler_reallocations_changed_size": 2.5,
              "devices": []
            }
        """.trimIndent()))

        assertNotNull(info)
        assertNull(info!!.schedulerReallocationsSameSize)
        assertNull(info.schedulerReallocationsChangedSize)
    }

    @Test
    fun modelOnlyTelemetryRemainsAvailableWithoutInputMeasurements() {
        val info = DraftMemoryInfo.of(JSONObject("""
            {
              "available": true,
              "input_available": false,
              "model_source_bytes": 125,
              "model_total_bytes": 125,
              "model_unclassified_bytes": 25,
              "model_bytes_consistent": true,
              "devices": [{
                "device": "unknown",
                "model_bytes": 25,
                "model_available": true,
                "kv_state_bytes": 0,
                "compute_bytes": 0,
                "input_bytes": 0,
                "kv_state_available": false,
                "compute_available": false,
                "input_available": false,
                "input_kind": "unavailable"
              }]
            }
        """.trimIndent()))

        assertNotNull(info)
        assertTrue(info!!.available)
        assertFalse(info.inputAvailable)
        assertEquals(125L, info.modelSourceBytes)
        assertEquals(125L, info.modelTotalBytes)
        assertEquals(25L, info.modelUnclassifiedBytes)
        assertEquals(true, info.modelBytesConsistent)
        val device = info.devices.single()
        assertFalse(device.kvStateAvailable)
        assertFalse(device.computeAvailable)
        assertFalse(device.inputAvailable)
    }

    @Test
    fun parsesPerDeviceModelWeightsWithoutDoubleCountingUnknownAllocations() {
        val info = DraftMemoryInfo.of(JSONObject("""
            {
              "available": true,
              "model_source_bytes": 3073,
              "model_total_bytes": 3073,
              "model_unclassified_bytes": 25,
              "model_bytes_consistent": true,
              "devices": [
                {"device": "GPU0", "model_bytes": 2048, "model_available": true},
                {"device": "GPU1", "model_bytes": 1000, "model_available": true},
                {"device": "unknown", "model_bytes": 25, "model_available": true}
              ]
            }
        """.trimIndent()))

        assertNotNull(info)
        assertEquals(3073L, info!!.modelTotalBytes)
        assertEquals(25L, info.modelUnclassifiedBytes)
        assertEquals(listOf("GPU0", "GPU1", "unknown"), info.devices.map { it.device })
        assertEquals(listOf(2048L, 1000L, 25L), info.devices.map { it.modelBytes })
        assertTrue(info.devices.all { it.modelAvailable })
        assertEquals(info.modelTotalBytes, info.devices.sumOf { it.modelBytes })
    }

    @Test
    fun perDeviceModelAvailabilityRequiresAValidByteCountAndExplicitFlag() {
        val info = DraftMemoryInfo.of(JSONObject("""
            {
              "available": true,
              "devices": [
                {"device": "GPU0", "model_bytes": 0, "model_available": true},
                {"device": "GPU1", "model_bytes": 12, "model_available": false},
                {"device": "GPU2", "model_bytes": null, "model_available": true},
                {"device": "GPU3", "model_bytes": "12", "model_available": true},
                {"device": "GPU4", "model_bytes": 12.5, "model_available": true},
                {"device": "GPU5", "model_bytes": -1, "model_available": true},
                {"device": "GPU6", "model_bytes": 12}
              ]
            }
        """.trimIndent()))

        assertNotNull(info)
        val devices = info!!.devices
        assertEquals(0L, devices[0].modelBytes)
        assertTrue(devices[0].modelAvailable)
        assertEquals(12L, devices[1].modelBytes)
        assertFalse(devices[1].modelAvailable)
        for (index in 2..6) assertFalse(devices[index].modelAvailable)
    }

    @Test
    fun stateSnapshotsClearOldDraftMemoryDuringUnloadAndModelReplacement() {
        val modelA = ServerInfo.of(JSONObject("""
            {
              "version": "new",
              "state": "ready",
              "model": {"name": "model-a.gguf"},
              "draft_memory": {
                "available": true,
                "devices": [
                  {"device": "GPU0", "model_bytes": 2048, "model_available": true},
                  {"device": "unknown", "model_bytes": 25, "model_available": true}
                ]
              }
            }
        """.trimIndent()))
        assertEquals(listOf("GPU0", "unknown"), modelA.draftMemory?.devices?.map { it.device })

        val loadingModelB = ServerInfo.of(JSONObject("""
            {"version": "new", "state": "loading", "model": null}
        """.trimIndent()))
        assertNull(loadingModelB.model)
        assertNull(loadingModelB.draftMemory)

        val modelB = ServerInfo.of(JSONObject("""
            {
              "version": "new",
              "state": "ready",
              "model": {"name": "model-b.gguf"},
              "draft_memory": {
                "available": true,
                "devices": [
                  {"device": "GPU1", "model_bytes": 4096, "model_available": true}
                ]
              }
            }
        """.trimIndent()))
        assertEquals("model-b.gguf", modelB.model?.name)
        assertEquals(listOf("GPU1"), modelB.draftMemory?.devices?.map { it.device })
        assertEquals(listOf(4096L), modelB.draftMemory?.devices?.map { it.modelBytes })

        val unloaded = ServerInfo.of(JSONObject("""
            {"version": "new", "state": "empty", "model": null, "draft_memory": null}
        """.trimIndent()))
        assertNull(unloaded.model)
        assertNull(unloaded.draftMemory)

        val failedReload = ServerInfo.of(JSONObject("""
            {"version": "new", "state": "error", "model": null}
        """.trimIndent()))
        assertNull(failedReload.draftMemory)
    }


}
