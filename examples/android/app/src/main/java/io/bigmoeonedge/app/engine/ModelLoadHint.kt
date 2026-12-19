package io.bigmoeonedge.app.engine

import io.bigmoeonedge.app.text.Words
import java.util.Locale

/**
 * Adds a short, actionable explanation only for diagnostics emitted by this engine.
 * The original server message remains visible beside the hint for full troubleshooting.
 */
object ModelLoadHint {
    fun forError(error: String): String? {
        val message = error.lowercase(Locale.ROOT)
        val key = when {
            "cannot read the model file's metadata:" in message ->
                "models.loadHint.metadata"
            "not a moe this engine streams:" in message ->
                "models.loadHint.streaming"
            "has no vision encoder: this engine reads images only" in message ->
                "models.loadHint.projector"
            "the model file declares no architecture" in message ||
                "this model has no experts" in message ||
                "is more than the model's experts" in message ->
                "models.loadHint.experts"
            "out of memory" in message ||
                "not enough memory" in message ||
                "insufficient memory" in message ->
                "models.loadHint.memory"
            "the model could not be opened on " in message ->
                "models.loadHint.deviceOpen"
            "{device-list} names device" in message ||
                "{device-split} names device" in message ||
                "{draft-device} names no device" in message ->
                "models.loadHint.deviceMissing"
            else -> return null
        }
        return Words.t(key)
    }
}
