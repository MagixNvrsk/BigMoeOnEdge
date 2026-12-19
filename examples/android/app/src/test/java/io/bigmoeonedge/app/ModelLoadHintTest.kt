package io.bigmoeonedge.app

import io.bigmoeonedge.app.engine.ModelLoadHint
import org.junit.Assert.assertNotNull
import org.junit.Assert.assertNull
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
    fun leavesUnknownDiagnosticsUnclassified() {
        assertNull(ModelLoadHint.forError("the compute backend failed: vendor error 17"))
        assertNull(ModelLoadHint.forError(""))
    }
}
