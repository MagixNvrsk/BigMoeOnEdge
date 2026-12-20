package io.bigmoeonedge.app

import io.bigmoeonedge.app.engine.ModelLoadHint
import org.junit.Assert.assertNotNull
import org.junit.Assert.assertNull
import org.junit.Assert.assertEquals
import org.junit.Test

class ModelLoadHintTest {
    @Test
    fun explainsKnownEngineDiagnostics() {
        val cases = listOf(
            "cannot read the model file's metadata: model.gguf",
            "not a MoE this engine streams: dense architecture",
            "the projector in mmproj.gguf has no vision encoder: this engine reads images only",
            "the configured expert count was set, but this model has no experts",
        )
        cases.forEach { assertNotNull(it, ModelLoadHint.forError(it)) }
    }

    @Test
    fun explainsMemoryAndDeviceDiagnosticsWithoutGuessingForOtherFailures() {
        val cases = listOf(
            "CUDA error: out of memory",
            "the model could not be opened on Vulkan0 (allocation refused, 128 MiB free there)",
            "{device-list} names device 'CUDA1', which this build does not have: plan again on this machine",
            "{device-split} names device 'Metal', which this build does not have: plan again on this machine",
            "{draft-device} names no device this build has: CUDA0",
        )
        cases.forEach { assertNotNull(it, ModelLoadHint.forError(it)) }
        assertNull(ModelLoadHint.forError("driver initialization failed with code 42"))
    }

    @Test
    fun exposesOnlyStableCategoriesForDiagnosticLogs() {
        assertEquals("memory", ModelLoadHint.categoryForError("CUDA error: out of memory"))
        assertEquals("device_open", ModelLoadHint.categoryForError("the model could not be opened on Vulkan0 (private details)"))
        assertEquals("device_missing", ModelLoadHint.categoryForError("{device-list} names device CUDA1"))
        assertNull(ModelLoadHint.categoryForError("driver initialization failed with code 42"))
    }

    @Test
    fun leavesUnknownDiagnosticsUnclassified() {
        assertNull(ModelLoadHint.forError("the compute backend failed: vendor error 17"))
        assertNull(ModelLoadHint.forError(""))
    }
}
