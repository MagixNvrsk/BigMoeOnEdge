package io.bigmoeonedge.app.engine

import io.bigmoeonedge.app.text.Words
import java.util.Locale

/**
 * Adds a short, actionable explanation only for diagnostics emitted by this engine.
 * The original server message remains visible beside the hint for full troubleshooting.
 */
object ModelLoadHint {
    fun forError(error: String): String? = categoryForError(error)?.let { category ->
        val key = when (category) {
            "metadata" -> "models.loadHint.metadata"
            "streaming" -> "models.loadHint.streaming"
            "projector" -> "models.loadHint.projector"
            "experts" -> "models.loadHint.experts"
            "memory" -> "models.loadHint.memory"
            "device_open" -> "models.loadHint.deviceOpen"
            "device_missing" -> "models.loadHint.deviceMissing"
            else -> return null
        }
        Words.t(key)
    }

    /** A stable, non-sensitive classification suitable for diagnostic logs. */
    fun categoryForError(error: String): String? {
        val message = error.lowercase(Locale.ROOT)
        return when {
            "cannot read the model file's metadata:" in message -> "metadata"
            "not a moe this engine streams:" in message -> "streaming"
            "has no vision encoder: this engine reads images only" in message -> "projector"
            "the model file declares no architecture" in message ||
                "this model has no experts" in message ||
                "is more than the model's experts" in message -> "experts"
            "out of memory" in message ||
                "not enough memory" in message ||
                "insufficient memory" in message -> "memory"
            "the model could not be opened on " in message -> "device_open"
            "{device-list} names device" in message ||
                "{device-split} names device" in message ||
                "{draft-device} names no device" in message -> "device_missing"
            else -> null
        }
    }
}
