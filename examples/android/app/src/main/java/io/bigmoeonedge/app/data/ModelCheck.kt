package io.bigmoeonedge.app.data

import org.json.JSONObject
import io.bigmoeonedge.app.text.Words

/**
 * The server's check of a catalog entry against this phone, before its download
 * (`POST /api/models/inspect`; docs/server-api.md, "Models"), as a first run holds it: asked when a
 * model is picked and kept for the visit. The server owns every threshold and stable verdict code;
 * this screen localizes the summary, disk and memory explanations from those codes and their figures.
 * The web UI's
 * `ui/src/lib/modelCheck.ts`.
 */
data class ModelCheck(
    /** False when the storage cannot take the download, or the file is not a model. */
    val downloadable: Boolean,
    /** The answer in one sentence with no engine term; "" from an older server. */
    val summary: String,
    /** The tone it is said in: "ok", "warn", "err", or "" where nothing is claimed. */
    val tone: String,
    /** The engine's own line and its two sentences, for whoever asks how it was checked. */
    val headline: String,
    val disk: String,
    val memory: String,
    val mode: String,
    /** The server's words for the model list (docs/server-api.md, `POST /api/models/inspect`): it can be
     *  downloaded and fits or runs whole from its file; on top, it answers at a reader's pace or faster. */
    val runsHere: Boolean = false,
    val goodHere: Boolean = false,
    /** A list offers it here (`verdict.offered`): false for too few bits a weight, or a dense model
     *  past memory (docs/server-api.md). True from an older server. */
    val offered: Boolean = true,
    /** The fit as a code (`verdict.fit`): only to pick the word, never re-decided here. */
    val fit: String = "",
    /** The entry's title and quantization as checked: a discovered family's are the picked variant's. */
    val title: String = "",
    val quant: String = "",
    /** The checked file's bytes, and the memory the verdict weighed it against (0 when unknown). */
    val bytes: Long = 0,
    val budget: Long = 0,
    /** The model's weights (`model.n_params`, 0 when the header was not read), and them in words. */
    val nParams: Long = 0,
    val sizeText: String = "",
    /** Tokens a second here once the phone is measured; null before, or when not priced. */
    val tokS: Double? = null,
    /** The rules' own price and the factor this phone's answers set it right by (`calibration`). */
    val plannedTokS: Double? = null,
    val calibration: Double? = null,
    /** The estimate is the last one kept from before a restart, not priced again yet. */
    val kept: Boolean = false,
    val scopeText: String = "",
    /** A discovered family's variant picked for this phone: the file Get adds. */
    val picked: PickedVariant? = null,
) {
    /** The sentence to show: the plain one, or the headline of a server that has none. */
    val sentence: String get() = summary.ifEmpty { headline.ifEmpty { mode } }

    companion object {
        private fun JSONObject.positive(key: String): Double? = optDouble(key, Double.NaN).takeIf { it > 0 }

        private fun diskText(v: JSONObject): String {
            val args = v.optJSONObject("disk_args") ?: JSONObject()
            val needed = formatBytes(args.optLong("needed_bytes", 0))
            val present = args.optLong("present_bytes", 0)
            val free = formatBytes(args.optLong("free_bytes", 0))
            return when (v.optString("disk_code")) {
                "unknown" -> Words.t("hf.disk.unknown")
                "insufficient" -> Words.t("hf.disk.insufficient", "needed" to needed, "free" to free)
                "enough" -> if (present > 0) {
                    Words.t("hf.disk.enoughPresent", "needed" to needed, "present" to formatBytes(present), "free" to free)
                } else {
                    Words.t("hf.disk.enough", "needed" to needed, "free" to free)
                }
                else -> v.optString("disk", "")
            }
        }

        private fun memoryText(v: JSONObject): String {
            val args = v.optJSONObject("memory_args") ?: JSONObject()
            val file = formatBytes(args.optLong("file_bytes", 0))
            val budget = formatBytes(args.optLong("budget_bytes", 0))
            val resident = formatBytes(args.optLong("resident_bytes", 0))
            val mapped = formatBytes(args.optLong("mapped_bytes", 0))
            val cycle = formatBytes(args.optLong("token_cycle_bytes", 0))
            val refusal = args.optString("refusal", "")
            val line = when (v.optString("memory_code")) {
                "unreadable" -> Words.t("hf.memory.unreadable")
                "projector" -> Words.t("hf.memory.projector")
                "adapter" -> Words.t("hf.memory.adapter")
                "draft" -> Words.t("hf.memory.draft")
                "other" -> Words.t("hf.memory.other")
                "dense_unknown" -> Words.t("hf.memory.denseUnknown", "size" to file)
                "dense_fits" -> Words.t("hf.memory.denseFits", "size" to file, "budget" to budget)
                "dense_slow" -> Words.t("hf.memory.denseSlow", "size" to file, "budget" to budget)
                "dense" -> if (args.optLong("budget_bytes", 0) > 0) {
                    Words.t("hf.memory.dense", "size" to file, "budget" to budget)
                } else {
                    Words.t("hf.memory.denseUnknown", "size" to file)
                }
                "moe_unstreamable" -> Words.t("hf.memory.moeUnstreamable", "reason" to if (refusal.isNotBlank()) ": $refusal" else "")
                "stream_unknown" -> Words.t("hf.memory.streamUnknown", "resident" to resident, "mapped" to mapped, "cycle" to cycle)
                "stream_fits" -> Words.t("hf.memory.streamFits", "resident" to resident, "cycle" to cycle, "budget" to budget)
                "stream_too_large" -> Words.t("hf.memory.streamTooLarge", "resident" to resident, "cycle" to cycle, "budget" to budget)
                else -> v.optString("memory", "")
            }
            val sessionModel = args.optString("session_model", "")
            if (sessionModel.isBlank()) return line
            val held = args.optLong("session_held_bytes", 0)
            val note = if (held > 0) {
                Words.t("hf.memory.sessionCredit", "size" to formatBytes(held), "model" to sessionModel)
            } else {
                Words.t("hf.memory.sessionUnloaded", "model" to sessionModel)
            }
            return listOf(line, note).filter { it.isNotBlank() }.joinToString(" ")
        }

        fun of(o: JSONObject): ModelCheck {
            val v = o.optJSONObject("verdict") ?: JSONObject()
            val est = o.optJSONObject("estimate")
            val model = o.optJSONObject("model")
            val machine = o.optJSONObject("machine")
            return ModelCheck(
                downloadable = v.optBoolean("downloadable", false),
                summary = when (v.optString("summary_code")) {
                    "unreadable" -> Words.t("advisor.summary.unreadable")
                    "projector" -> Words.t("advisor.summary.projector")
                    "adapter" -> Words.t("advisor.summary.adapter")
                    "draft" -> Words.t("advisor.summary.draft")
                    "not_model" -> Words.t("advisor.summary.notModel")
                    "whole_unknown" -> Words.t("advisor.summary.wholeUnknown")
                    "whole_fits" -> Words.t("advisor.summary.wholeFits")
                    "whole_slow" -> Words.t("advisor.summary.wholeSlow")
                    "stream_too_large" -> Words.t("advisor.summary.streamTooLarge")
                    "stream_fits" -> Words.t("advisor.summary.streamFits")
                    "stream_reads_storage" -> Words.t("advisor.summary.streamReadsStorage")
                    "stream_unknown" -> Words.t("advisor.summary.streamUnknown")
                    "no_disk" -> Words.t("advisor.summary.noDisk")
                    else -> v.optString("summary", "")
                },
                tone = v.optString("tone", ""),
                headline = v.optString("headline", ""),
                // Prefer stable codes and numeric arguments; older servers still supply English sentences.
                disk = diskText(v),
                memory = memoryText(v),
                mode = v.optString("mode", ""),
                runsHere = v.optBoolean("runs_here", false),
                goodHere = v.optBoolean("good_here", false),
                offered = v.optBoolean("offered", true),
                fit = v.optString("fit", ""),
                title = o.optString("title", ""),
                quant = o.optString("quant", ""),
                bytes = o.optLong("bytes", 0),
                // What the loaded model gives back counts, as the verdict counted it.
                budget = machine?.optLong("budget_if_loaded", 0)?.takeIf { it > 0 } ?: machine?.optLong("residency_budget", 0) ?: 0,
                nParams = model?.optLong("n_params", 0) ?: 0,
                sizeText = model?.optString("size_text", "").orEmpty(),
                tokS = est?.positive("tok_s"),
                plannedTokS = est?.positive("planned_tok_s"),
                calibration = est?.positive("calibration"),
                kept = est?.optBoolean("kept", false) ?: false,
                scopeText = when (est?.optString("scope_code")) {
                    "host_only" -> Words.t("advisor.scope.hostOnly")
                    "whole_machine" -> Words.t("advisor.scope.wholeMachine")
                    else -> est?.optString("scope_text", "").orEmpty()
                },
                picked = o.optJSONObject("picked")?.let {
                    PickedVariant(it.optString("id"), it.optString("name"), it.optString("quant"), it.optLong("bytes"))
                },
            )
        }
    }
}

/** The variant of a discovered family the server picked for this phone (`picked`). */
data class PickedVariant(val id: String, val name: String, val quant: String, val bytes: Long)

/** Where the check of one entry stands. */
sealed interface CheckState {
    data object Pending : CheckState
    data class Done(val check: ModelCheck) : CheckState
    data class Failed(val why: String) : CheckState
}

/** The tone the server said its sentence in; [Tone.NONE] where it claimed none, or while it is not known. */
fun checkTone(c: CheckState?): Tone = when ((c as? CheckState.Done)?.check?.tone) {
    "ok" -> Tone.OK
    "warn" -> Tone.WARN
    "err" -> Tone.ERR
    else -> Tone.NONE
}

/**
 * Whether the download may start: not while the check runs (its answer is a second away), and not
 * when the server said the model cannot be downloaded here. A check that could not be made refuses
 * nothing: the download has its own checks.
 */
fun mayDownload(c: CheckState?): Boolean = when (c) {
    null, CheckState.Pending -> false
    is CheckState.Failed -> true
    is CheckState.Done -> c.check.downloadable
}
