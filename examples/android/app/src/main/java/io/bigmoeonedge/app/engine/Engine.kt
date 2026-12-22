package io.bigmoeonedge.app.engine

import io.bigmoeonedge.app.chat.Chat

import android.content.Context
import android.os.SystemClock
import android.content.Intent
import androidx.core.content.ContextCompat
import io.bigmoeonedge.app.data.AppPrefs
import io.bigmoeonedge.app.data.EngineLog
import io.bigmoeonedge.app.data.CatalogEntry
import io.bigmoeonedge.app.data.DiscoveredModel
import io.bigmoeonedge.app.data.HfFacts
import io.bigmoeonedge.app.data.HfModels
import io.bigmoeonedge.app.data.HfSearch
import io.bigmoeonedge.app.data.hfSearchBody
import io.bigmoeonedge.app.data.hfRequestBody
import io.bigmoeonedge.app.data.ModelCheck
import io.bigmoeonedge.app.data.Telemetry
import io.bigmoeonedge.app.text.Words
import io.bigmoeonedge.app.data.applyDone
import io.bigmoeonedge.app.data.applyToken
import kotlinx.coroutines.CoroutineScope
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.Job
import kotlinx.coroutines.SupervisorJob
import kotlinx.coroutines.delay
import kotlinx.coroutines.flow.MutableStateFlow
import kotlinx.coroutines.flow.StateFlow
import kotlinx.coroutines.flow.asStateFlow
import kotlinx.coroutines.flow.update
import kotlinx.coroutines.launch
import kotlinx.coroutines.withContext
import org.json.JSONArray
import org.json.JSONObject
import java.net.ConnectException
import java.net.SocketTimeoutException
import java.util.Locale
import java.util.concurrent.atomic.AtomicLong
import kotlin.coroutines.cancellation.CancellationException

// ── what the server says, as the screens read it ──

data class ModelInfo(
    val name: String,
    val path: String,
    val arch: String,
    val nCtx: Int,
    val nExpertUsed: Int,
    val thinkCtl: String, // template | prefill | none
    val loadS: Double,
    val streaming: Boolean,
    /** What a CPU figure is read against: the session's compute threads, and every busy thread. */
    val computeThreads: Int,
    val busyThreads: Int,
    /** The context against what a client of the server sends; null from a server that does not say. */
    val ctxAdvice: CtxAdvice? = null,
    /** The model reads images: it was loaded with its projector file (docs/server-api.md, "Images"). */
    val vision: Boolean = false,
) {
    /** The name a person reads over an answer: the file's, without `.gguf` or a shard's `-00001-of-00003`. */
    val label: String
        get() = name.removeSuffix(".gguf").replace(SHARD, "").ifEmpty { name }

    companion object {
        private val SHARD = Regex("-\\d{5}-of-\\d{5}$")

        fun of(o: JSONObject?): ModelInfo? {
            if (o == null) return null
            return ModelInfo(
                o.optString("name"), o.optString("path"), o.optString("arch"), o.optInt("n_ctx"),
                o.optInt("n_expert_used"), o.optString("think_ctl", "template"), o.optDouble("load_s", 0.0),
                o.optBoolean("streaming", false), o.optInt("compute_threads", 0), o.optInt("busy_threads", 0),
                CtxAdvice.of(o.optJSONObject("ctx_advice")), o.optBoolean("vision", false),
            )
        }
    }
}

/**
 * `model.ctx_advice` (docs/server-api.md): the context a client of the server needs, whether the
 * session's is below it, the parameter that raises it, whether a request was refused for it since
 * the load, and whether to warn (short, and served on the network or refused). The app shows these
 * and names neither the number nor the key (engine/ContextAdvice.kt).
 */
data class CtxAdvice(
    val recommended: Int,
    val short: Boolean,
    val param: String,
    val warn: Boolean = false,
    val refused: Boolean = false,
) {
    companion object {
        fun of(o: JSONObject?): CtxAdvice? {
            if (o == null || !o.has("recommended") || o.optString("param").isEmpty()) return null
            return CtxAdvice(o.optInt("recommended"), o.optBoolean("short", false), o.optString("param"),
                o.optBoolean("warn", false), o.optBoolean("refused", false))
        }
    }
}

data class DraftMemoryDeviceInfo(
    val device: String,
    val modelBytes: Long,
    val modelAvailable: Boolean,
    val kvStateBytes: Long,
    val computeBytes: Long,
    val inputBytes: Long,
    val kvStateAvailable: Boolean,
    val computeAvailable: Boolean,
    val inputAvailable: Boolean,
    /** dedicated_buffer | host_rows | mixed | unavailable */
    val inputKind: String,
    val schedulerComputePeakBytes: Long = 0L,
    val schedulerCapacityChanges: Long = 0L,
    val schedulerComputeAvailable: Boolean = false,
    val schedulerCapacityChanged: Boolean = false,
)

data class DraftMemoryInfo(
    val available: Boolean,
    val inputAvailable: Boolean,
    val devices: List<DraftMemoryDeviceInfo>,
    /** allocated_buffers | expected_no_alloc | unavailable */
    val schedulerComputeSource: String = "unavailable",
    /** Null when an older server omits the counters or a response reports an invalid value. */
    val schedulerReallocationsSameSize: Long? = null,
    val schedulerReallocationsChangedSize: Long? = null,
    /** Model-weight accounting; null means the server predates this field or did not report it. */
    val modelSourceBytes: Long? = null,
    val modelTotalBytes: Long? = null,
    val modelUnclassifiedBytes: Long? = null,
    val modelBytesConsistent: Boolean? = null,
) {
    companion object {
        private fun JSONObject.longIfPresent(key: String): Long? = when (val value = opt(key)) {
            is Byte, is Short, is Int, is Long -> (value as Number).toLong().takeIf { it >= 0L }
            is java.math.BigInteger -> value
                .takeIf { it.signum() >= 0 && it <= java.math.BigInteger.valueOf(Long.MAX_VALUE) }
                ?.toLong()
            else -> null
        }

        private fun JSONObject.booleanIfPresent(key: String): Boolean? =
            opt(key) as? Boolean

        private fun JSONObject.stringIfPresent(key: String, fallback: String): String =
            (opt(key) as? String) ?: fallback

        fun of(o: JSONObject?): DraftMemoryInfo? {
            if (o == null) return null
            val rows = o.optJSONArray("devices")
            val devices = if (rows == null) emptyList() else (0 until rows.length()).mapNotNull { i ->
                val d = rows.optJSONObject(i) ?: return@mapNotNull null
                val modelBytes = d.longIfPresent("model_bytes")
                val kvBytes = d.longIfPresent("kv_state_bytes")
                val computeBytes = d.longIfPresent("compute_bytes")
                val inputBytes = d.longIfPresent("input_bytes")
                val schedulerPeakBytes = d.longIfPresent("scheduler_compute_peak_bytes")
                val schedulerChanges = d.longIfPresent("scheduler_capacity_changes")
                DraftMemoryDeviceInfo(
                    device = d.stringIfPresent("device", "unknown"),
                    modelBytes = modelBytes ?: 0L,
                    modelAvailable = d.booleanIfPresent("model_available") == true && modelBytes != null,
                    kvStateBytes = kvBytes ?: 0L,
                    computeBytes = computeBytes ?: 0L,
                    inputBytes = inputBytes ?: 0L,
                    kvStateAvailable = d.booleanIfPresent("kv_state_available") == true && kvBytes != null,
                    computeAvailable = d.booleanIfPresent("compute_available") == true && computeBytes != null,
                    inputAvailable = d.booleanIfPresent("input_available") == true && inputBytes != null,
                    inputKind = d.stringIfPresent("input_kind", "unavailable"),
                    schedulerComputePeakBytes = schedulerPeakBytes ?: 0L,
                    schedulerCapacityChanges = schedulerChanges ?: 0L,
                    schedulerComputeAvailable = d.booleanIfPresent("scheduler_compute_available") == true &&
                        schedulerPeakBytes != null && schedulerChanges != null,
                    schedulerCapacityChanged = d.booleanIfPresent("scheduler_capacity_changed") == true,
                )
            }
            return DraftMemoryInfo(
                available = o.booleanIfPresent("available") == true,
                inputAvailable = o.booleanIfPresent("input_available") == true,
                devices = devices,
                schedulerComputeSource = o.stringIfPresent("scheduler_compute_source", "unavailable"),
                schedulerReallocationsSameSize = o.longIfPresent("scheduler_reallocations_same_size"),
                schedulerReallocationsChangedSize = o.longIfPresent("scheduler_reallocations_changed_size"),
                modelSourceBytes = o.longIfPresent("model_source_bytes"),
                modelTotalBytes = o.longIfPresent("model_total_bytes"),
                modelUnclassifiedBytes = o.longIfPresent("model_unclassified_bytes"),
                modelBytesConsistent = o.booleanIfPresent("model_bytes_consistent"),
            )
        }
    }
}

/** `GET /api/info`, and every `state` event. */
data class ServerInfo(
    val version: String,
    val plannerAvailable: Boolean,
    val state: String, // empty | loading | ready | error
    val error: String,
    val model: ModelInfo?,
    val generating: Boolean,
    val ramTotalMib: Long,
    val ramAvailableMib: Long,
    /** While planning or loading: the seconds since that load began; -1 from an older server. */
    val loadElapsedS: Double,
    /** The processor threads the server sees; 0 when it does not say. */
    val cpuThreads: Int = 0,
    /** Actual per-device Draft runtime buffers; null when an older server omits this telemetry. */
    val draftMemory: DraftMemoryInfo? = null,
) {
    val ready get() = state == "ready" && model != null

    companion object {
        fun of(o: JSONObject): ServerInfo {
            val host = o.optJSONObject("host")
            return ServerInfo(
                version = o.optString("version"),
                plannerAvailable = o.optBoolean("planner_available", false),
                state = o.optString("state", "empty"),
                error = o.optString("error"),
                model = ModelInfo.of(o.optJSONObject("model")),
                generating = o.optBoolean("generating", false),
                ramTotalMib = host?.optLong("ram_total_mib", 0) ?: 0,
                ramAvailableMib = host?.optLong("ram_available_mib", 0) ?: 0,
                loadElapsedS = o.optDouble("load_elapsed_s", -1.0),
                cpuThreads = host?.optInt("cpu_threads", 0) ?: 0,
                draftMemory = DraftMemoryInfo.of(o.optJSONObject("draft_memory")),
            )
        }
    }
}

data class PlanDecision(
    val knob: String,
    val value: String,
    val source: String,
    val reason: String,
    /** The knob's settings label; empty when it is not a parameter. */
    val label: String = "",
    /** set | kept | notes: a setting the plan decided, one it left, a note that is no setting. */
    val group: String = "",
    /** The decision in one short line; [reason] is the full account. Empty from an older server. */
    val brief: String = "",
    /** [value] as a person reads it ("4.6 GiB", "pinned in memory"). */
    val valueText: String = "",
    /** Who computes what this setting decides in this plan, in its choices' words ("Where it runs"). */
    val nowText: String = "",
) {

    companion object {
        fun list(arr: JSONArray?): List<PlanDecision> = arr?.let { a ->
            (0 until a.length()).map { i ->
                val d = a.getJSONObject(i)
                PlanDecision(
                    d.optString("knob"), d.optString("value"), d.optString("source"), d.optString("reason"),
                    d.optString("label"), d.optString("group"), d.optString("brief"), d.optString("value_text"),
                    d.optString("now_text"),
                )
            }
        }.orEmpty()
    }
}

/** `GET /api/config`, and every `config` event: the values, and which of them the person set. */
data class ConfigState(
    val values: Map<String, Any?>,
    val userKeys: Set<String>,
    val valid: Boolean,
    val error: String,
    val reloadRequired: Boolean,
    val plan: List<PlanDecision>?,
    val autoPlan: Boolean,
    /** The user keys the server was launched with: "reset all my values" leaves them. */
    val launchKeys: Set<String> = emptySet(),
    /** The session-scoped parameters whose value differs from the loaded session's, in table order. */
    val reloadKeys: List<String> = emptyList(),
    /** Each setting as a person types it on the command line, where it has a flag. */
    val flags: Map<String, String> = emptyMap(),
    /** The settings the plan could not follow, each with why and what runs instead. */
    val unmet: Map<String, String> = emptyMap(),
) {
    fun value(key: String): Any? = values[key]
    fun text(key: String): String = values[key]?.toString().orEmpty()

    companion object {
        fun of(o: JSONObject): ConfigState {
            val v = o.optJSONObject("values") ?: JSONObject()
            val values = v.keys().asSequence().associateWith { k -> if (v.isNull(k)) null else v.get(k) }
            fun strings(k: String) = o.optJSONArray(k)?.let { a -> (0 until a.length()).map { a.getString(it) } }.orEmpty()
            fun words(k: String) = o.optJSONObject(k)?.let { m -> m.keys().asSequence().associateWith { m.getString(it) } }.orEmpty()
            val uk = strings("user_keys")
            return ConfigState(
                values = values,
                userKeys = uk.toSet(),
                valid = o.optBoolean("valid", true),
                error = o.optString("error"),
                reloadRequired = o.optBoolean("reload_required", false),
                plan = if (o.isNull("plan")) null else PlanDecision.list(o.optJSONArray("plan")),
                autoPlan = o.optBoolean("auto_plan", false),
                launchKeys = strings("launch_keys").toSet(),
                flags = words("flags"),
                unmet = words("unmet"),
                reloadKeys = strings("reload_keys"),
            )
        }
    }
}

data class LocalModel(
    val name: String,
    val path: String,
    /** The directory the server found it in: its models directory, or one the app gave it to scan. */
    val dir: String,
    /** The folder directly inside [dir] it sits in, "" when it is in [dir] itself. */
    val folder: String = "",
    val bytes: Long,
    val shards: Int,
    /** Every file of the model that is present, in shard order: what a delete removes. */
    val files: List<String>,
    val arch: String,
    val streamable: Boolean,
    val complete: Boolean,
    /** What the header says it is for: "model", "projector", "draft", "adapter", "other"; "" when unreadable (data/FileRole.kt). */
    val role: String = "",
    /** A companion file: the models listed that it goes with; null from a server that does not say. */
    val goesWith: List<String>? = null,
    /** The models a projector fits that no load pairs it with by itself: chosen in Settings. */
    val fits: List<String>? = null,
    /** A companion used only where it is chosen: the setting that names it, "" for the others. */
    val settingKey: String = "",
    val chosen: Boolean = false,
)

/** `GET /api/models`: the server's directories, and the catalog with the server's view of each entry. */
data class ModelsList(
    val modelsDir: String,
    val scanDirs: List<String>,
    val local: List<LocalModel>,
    val catalog: List<CatalogEntry>,
) {
    /** The name of every model file the server sees, shards included: what "on the device" means. */
    val fileNames: Set<String> get() = local.flatMap { m -> m.files.map { it.substringAfterLast('/') } }.toSet()

    companion object {
        private fun strings(a: JSONArray?): List<String> = a?.let { (0 until it.length()).map { i -> it.getString(i) } }.orEmpty()

        fun of(o: JSONObject): ModelsList {
            val local = o.optJSONArray("local")?.let { a ->
                (0 until a.length()).map { i ->
                    val m = a.getJSONObject(i)
                    LocalModel(
                        name = m.optString("name"),
                        path = m.optString("path"),
                        dir = m.optString("dir"),
                        folder = m.optString("folder", ""),
                        bytes = m.optLong("bytes"),
                        shards = m.optInt("shards", 1),
                        files = strings(m.optJSONArray("files")),
                        arch = m.optString("arch"),
                        streamable = m.optBoolean("streamable", false),
                        complete = m.optBoolean("complete", true),
                        role = m.optString("role", ""),
                        goesWith = m.optJSONArray("goes_with")?.let { strings(it) },
                        fits = m.optJSONArray("fits")?.let { strings(it) },
                        settingKey = m.optJSONObject("setting")?.optString("key", "").orEmpty(),
                        chosen = m.optJSONObject("setting")?.optBoolean("chosen", false) ?: false,
                    )
                }
            }.orEmpty()
            val catalog = o.optJSONArray("catalog")?.let { a ->
                (0 until a.length()).mapNotNull { i -> CatalogEntry.of(a.getJSONObject(i)) }
            }.orEmpty()
            return ModelsList(o.optString("models_dir"), strings(o.optJSONArray("scan_dirs")), local, catalog)
        }
    }
}

/** `GET /api/plan`. */
data class PlanResult(
    val available: Boolean,
    val error: String,
    val model: String,
    val machine: String,
    val regime: String,
    val declined: Boolean,
    val declineReason: String,
    val decisions: List<PlanDecision>,
    val args: List<String>,
    val notApplicable: List<String>,
    /** The settings the plan changed, decided on or kept for the person; null from a server that does not say. */
    val settled: List<String>?,
    val warning: String,
    val fromLastLoad: Boolean,
    val explain: String,
    /** What the plan decided, in one sentence; empty from a server that does not say. */
    val sentence: String = "",
    val lanes: List<PlanLane> = emptyList(),
    /** Decode as the plan priced it: seconds per token (0 = no prediction), cache hits (-1 = none). */
    val predictedSPerToken: Double = 0.0,
    val predictedHitPct: Double = -1.0,
    /** What the loaded model's last turn measured; compared to the prediction only under [fromLastLoad]. */
    val measured: PlanMeasured? = null,
    /** [measured] against the prediction in the server's words; sent only when the loaded model runs this plan. */
    val speedCheck: SpeedCheck? = null,
    val pools: List<PlanPool> = emptyList(),
    val devices: List<PlanDevice> = emptyList(),
    /** Why there is no device beyond the host, in words; empty when there is one. */
    val devicesNoneText: String = "",
    /** The server holds no plan yet (`?cached=1`): nothing was measured. */
    val none: Boolean = false,
    /** A measurement stopped on request (`POST /api/cancel`): nothing else is set, nothing was kept. */
    val cancelled: Boolean = false,
    /** The last plan held, read without measuring. */
    val cached: Boolean = false,
    /** The machine itself (`host`): its storage's read rate and the pictures of its own parts. */
    val host: PlanHost? = null,
    /** The model file's size (`model_facts.file_bytes`), 0 when the plan does not say. */
    val modelFileBytes: Long = 0,
    /** The model in words (`model_facts.size_text`): parameters, how many a token uses, bits each. */
    val modelSizeText: String = "",
) {
    companion object {
        private fun strings(a: JSONArray?): List<String> = a?.let { (0 until it.length()).map { i -> it.getString(i) } }.orEmpty()
        private fun objects(a: JSONArray?): List<JSONObject> = a?.let { (0 until it.length()).map { i -> it.getJSONObject(i) } }.orEmpty()

        fun of(o: JSONObject): PlanResult = base(o).copy(
            sentence = o.optJSONObject("summary")?.let { summary ->
                when (summary.optString("code")) {
                    "declined" -> summary.optString("sentence")
                    "experts_no_cache" -> Words.t("plan.summary.expertsNoCache")
                    "experts_cache" -> Words.t(
                        "plan.summary.expertsCache",
                        "cache" to summary.optString("cache_text"),
                    )
                    "fits" -> Words.t("plan.summary.fits")
                    "dense_oversized" -> Words.t("plan.summary.denseOversized")
                    "not_moe" -> Words.t("plan.summary.notMoe")
                    "unknown" -> Words.t("plan.summary.unknown")
                    else -> summary.optString("sentence")
                }
            }.orEmpty(),
            lanes = objects(o.optJSONObject("summary")?.optJSONArray("lanes")).map {
                PlanLane(
                    label = when (it.optString("phase")) {
                        "prompt" -> Words.t("plan.device.lane.prompt")
                        "tokens" -> Words.t("plan.device.lane.tokens")
                        else -> it.optString("label").ifEmpty { it.optString("phase") }
                    },
                    on = strings(it.optJSONArray("on")),
                    phase = it.optString("phase"),
                )
            },
            predictedSPerToken = o.optJSONObject("predicted")?.optDouble("s_per_token", 0.0) ?: 0.0,
            predictedHitPct = o.optJSONObject("predicted")?.optDouble("cache_hit_pct", -1.0) ?: -1.0,
            measured = o.optJSONObject("measured")?.let {
                PlanMeasured(it.optDouble("s_per_token", 0.0), it.optDouble("cache_hit_pct", -1.0), it.optInt("tokens"))
            },
            speedCheck = o.optJSONObject("speed_check")?.let {
                SpeedCheck(
                    it.optString("badge"),
                    when (it.optString("comparison_code")) {
                        "factor" -> Words.t("plan.speed.against.factor", "rate" to it.optString("expected_rate"))
                        "percent" -> Words.t("plan.speed.against.percent", "rate" to it.optString("expected_rate"))
                        else -> it.optString("against")
                    },
                    it.optString("tone") == "ok",
                )
            },
            pools = objects(o.optJSONObject("memory")?.optJSONArray("pools")).map { p ->
                PlanPool(
                    label = p.optString("label").ifEmpty { p.optString("name") },
                    estimated = p.optBoolean("estimated"),
                    capBytes = p.optLong("cap_bytes"),
                    lockedBytes = p.optLong("locked_bytes"),
                    name = p.optString("name"),
                    heldBytes = p.optLong("held_bytes"),
                    rows = objects(p.optJSONArray("rows")).map {
                        PlanRow(it.optString("label").ifEmpty { it.optString("name") }, it.optLong("bytes"), it.optBoolean("locked"), it.optBoolean("in_turn"))
                    },
                )
            },
            devices = objects(o.optJSONArray("devices")).map {
                val uses = strings(it.optJSONArray("uses"))
                val status = it.optString("status")
                val fallbackBadge = it.optString("badge").ifEmpty { status }
                val promptRatio = it.optDouble("prompt_ratio", 0.0)
                val badge = when (status) {
                    "refused" -> Words.t("plan.device.badge.refused")
                    "unusable" -> Words.t("plan.device.badge.unusable")
                    "unused" -> Words.t("plan.device.badge.unused")
                    "used" -> uses.mapNotNull { use ->
                        when (use) {
                            "layers" -> Words.t("plan.device.use.layers")
                            "prompt" -> Words.t("plan.device.use.prompt")
                            "tokens" -> Words.t("plan.device.use.tokens")
                            else -> null
                        }
                    }.joinToString(" · ").ifEmpty { fallbackBadge }
                    else -> fallbackBadge
                }
                PlanDevice(
                    name = it.optString("name"),
                    description = it.optString("description"),
                    cpu = it.optBoolean("cpu"),
                    layerCount = it.optInt("layer_count", 0),
                    layerCountKnown = it.optBoolean("layer_count_known", false),
                    promptRatio = promptRatio,
                    rateText = when {
                        it.optBoolean("cpu") -> Words.t("plan.device.rate.reference")
                        promptRatio <= 0.0 -> Words.t("plan.device.rate.unmeasured")
                        else -> Words.t(
                            "plan.device.rate.prompt",
                            "ratio" to String.format(
                                Locale.US,
                                if (promptRatio >= 10.0) "%.0f" else "%.1f",
                                promptRatio,
                            ),
                        )
                    },
                    status = status,
                    badge = badge,
                    why = Words.t(
                        planDeviceWhyKey(it.optString("why_code")),
                        "device" to it.optString("why_device").ifEmpty { it.optString("name") },
                    ),
                    kind = it.optString("kind"),
                    backend = it.optString("backend"),
                    picture = PlanPicture.of(it.optJSONObject("picture")),
                    uses = uses,
                    whyCode = it.optString("why_code"),
                    stateCode = it.optString("state_code"),
                )
            },
            devicesNoneText = when (o.optString("devices_none")) {
                "build" -> Words.t("plan.device.none.build")
                "machine" -> Words.t("plan.device.none.machine")
                "not_probed" -> Words.t("plan.device.none.notProbed")
                else -> o.optString("devices_none_text")
            },
            none = o.optBoolean("none", false),
            cached = o.optBoolean("cached", false),
            host = o.optJSONObject("host")?.let {
                PlanHost(
                    memoryTotal = it.optLong("memory_total"),
                    storageMibs = it.optDouble("storage_mibs", 0.0),
                    memoryPicture = PlanPicture.of(it.optJSONObject("memory_picture")),
                    storagePicture = PlanPicture.of(it.optJSONObject("storage_picture")),
                    holdable = it.optLong("holdable"),
                    text = when (it.optString("text_code")) {
                        "memory_available" -> Words.t(
                            "plan.host.memoryAvailable",
                            "total" to it.optString("memory_total_text"),
                            "free" to it.optString("holdable_text"),
                        )
                        "memory_unknown" -> Words.t(
                            "plan.host.memoryUnknown",
                            "total" to it.optString("memory_total_text"),
                        )
                        else -> it.optString("text")
                    },
                )
            },
            modelFileBytes = o.optJSONObject("model_facts")?.optLong("file_bytes") ?: 0,
            modelSizeText = o.optJSONObject("model_facts")?.optString("size_text").orEmpty(),
        )

        private fun base(o: JSONObject): PlanResult = PlanResult(
            available = o.optBoolean("available", false),
            error = o.optString("error").ifEmpty { o.optString("reason") },
            model = o.optString("model"),
            machine = o.optString("machine"),
            regime = o.optString("regime"),
            declined = o.optBoolean("streaming_declined", false),
            declineReason = o.optString("decline_reason"),
            decisions = PlanDecision.list(o.optJSONArray("decisions")),
            args = strings(o.optJSONArray("args")),
            notApplicable = strings(o.optJSONArray("not_applicable")),
            settled = o.optJSONArray("settled")?.let { strings(it) },
            warning = when (o.optString("warning_code")) {
                "measured_loaded" -> Words.t("plan.warning.measuredLoaded")
                else -> o.optString("warning")
            },
            fromLastLoad = o.optBoolean("from_last_load", false),
            explain = o.optString("explain"),
            cancelled = o.optBoolean("cancelled", false),
        )
    }
}

// The plan as the Plan screen draws it (server/plan_view.h). Every word arrives from the server;
// a code (`status`) is kept only to pick a colour.

/** Which phase runs where, in words, on these devices by name. */
data class PlanLane(val label: String, val on: List<String>, val phase: String = "")

data class PlanMeasured(val sPerToken: Double, val cacheHitPct: Double, val tokens: Int)

/** Measured decode against the plan's, as the server words it (`speed_check`): a badge ("+26%",
 *  "84x"), what it is set against, and whether the run met the plan (`tone`), for the colour. */
data class SpeedCheck(val badge: String, val against: String, val ok: Boolean)

/** One line of the memory ledger. `inTurn`: lent by the expert cache while a prompt runs. */
data class PlanRow(val label: String, val bytes: Long, val locked: Boolean, val inTurn: Boolean)

/** One memory pool: the host's, or a device's own. `estimated`: a fallback allocation, not an exact per-device projection. */
data class PlanPool(
    val label: String,
    val estimated: Boolean,
    val capBytes: Long,
    val lockedBytes: Long,
    val rows: List<PlanRow>,
    /** `host` for what the process may hold, the device's own otherwise. */
    val name: String = "",
    val heldBytes: Long = 0,
)

/** A device the plan saw: its rate and badge in words, its role as a code, and why. */
data class PlanDevice(
    val name: String,
    val description: String,
    val cpu: Boolean,
    val promptRatio: Double,
    val rateText: String,
    val status: String,
    val badge: String,
    val why: String,
    /** `cpu`, `card` or `shared`: what the device is, for a UI to draw it by. */
    val kind: String = "",
    val backend: String = "",
    val picture: PlanPicture? = null,
    /** Stable role codes from the planner, used to render a localized badge. */
    val uses: List<String> = emptyList(),
    /** Stable planner reason code; free-form explanation stays out of diagnostic logs. */
    val whyCode: String = "",
    /** Evidence-based planner state: selected, detected, probe_failed, results_mismatch, cpu_selected, cpu_reference. */
    val stateCode: String = "",
    /** Exact count from the resolved device split; unknown when the fitter did not provide one. */
    val layerCount: Int = 0,
    val layerCountKnown: Boolean = false,
)

/**
 * The picture a part of the machine is shown with (`picture`, from catalog/devices.json): `src` a
 * path under the web UI's folder. The apps draw it from their own copy of the drawing that file is
 * ([name]); a picture they do not carry leaves the plate empty.
 */
data class PlanPicture(val src: String, val alt: String) {
    /** The drawing's name: the file's, without its folder or extension. */
    val name: String get() = src.substringAfterLast('/').substringBeforeLast('.')

    companion object {
        fun of(o: JSONObject?): PlanPicture? =
            o?.optString("src")?.takeIf { it.isNotEmpty() }?.let { PlanPicture(it, o.optString("alt")) }
    }
}

/** The machine as a person reads it (`host`): its memory, its storage's read rate (MiB/s, 0 unmeasured), its parts' pictures. */
data class PlanHost(
    val memoryTotal: Long,
    val storageMibs: Double,
    val memoryPicture: PlanPicture?,
    val storagePicture: PlanPicture?,
    /** What a model may hold of the memory now (`holdable`), and the server's sentence about it. */
    val holdable: Long = 0,
    val text: String = "",
)

/** A `plan_progress` event: a stage of the measurement starting, with its words. */
data class PlanProgress(val step: String, val label: String, val index: Int, val count: Int)

/** Everything the screens observe about the engine. Immutable snapshots on one StateFlow. */
data class EngineUi(
    val serverUp: Boolean = false,
    /** Why the server is not up: it has not started yet, it died (with its stderr), it was stopped. */
    val serverError: String? = null,
    /**
     * The engine ended on its own (a crash) and this app started it again: said where models are
     * loaded until the next load begins, since the restarted engine has no model and no error of its own.
     */
    val crashNote: String? = null,
    /** How the running server was started: on the network with the key, or on loopback. */
    val shared: Boolean = false,
    /** The port the running server took (ListenPort), once it has: null while it starts. */
    val port: Int? = null,
    /** The system refuses this app any socket, loopback included: only the person can fix it (#298). */
    val networkDenied: Boolean = false,
    val info: ServerInfo? = null,
    val params: List<ParamSpec>? = null,
    val config: ConfigState? = null,
    val models: ModelsList? = null,
    val live: Telemetry = Telemetry(),
    val lastDone: JSONObject? = null,
    val cpuTempC: Double? = null,
    /** The stage a measurement is in; null when none runs. */
    val planProgress: PlanProgress? = null,
    /**
     * When the load in progress began (wall clock, ms), 0 when none is: from the seconds the server
     * reports (`load_elapsed_s`) and the moment they arrived, so a screen that shows the count can be
     * left and come back to without starting from zero, and shows the same seconds as every other UI.
     */
    val loadStartedAt: Long = 0L,
    /**
     * The plan the server holds for the chosen model (`GET /api/plan?cached=1`, never a measurement):
     * read when the server is reached, when a session opens and when a turn ends, so the Plan screen
     * opens on it at once and its measured figures land when the answer does, whichever screen is open.
     */
    val plan: PlanResult? = null,
    val planError: String = "",
    /** Answers timed since the server started: each sets the model list's speeds right again. */
    val turnsDone: Int = 0,
    /** Bumped on each `discover` event: the server's sources were looked at again. */
    val discoverSeq: Int = 0,
    /** A measurement asked for (`?measure=1`) is in flight: the person's tap, never automatic. */
    val measuring: Boolean = false,
    /** Stop was asked for the measurement or load under way; cleared once the engine has settled. */
    val stopping: Boolean = false,
    /** What the last Stop ended ([STOPPED_LOAD], [STOPPED_MEASURE]), said until the next starts; "" none. */
    val stopped: String = "",
    /**
     * How many measurements and loads were seen starting, by this app or any other client: the app
     * opens the Wizard on each, where its progress and its plan are shown (as every UI does).
     */
    val starts: Int = 0,
) {
    val ready get() = serverUp && info?.ready == true
    val generating get() = info?.generating == true
    val loading get() = info?.state == "loading" || info?.state == "planning"
    /** Something Stop can end runs: a measurement (with or without a model) or a load. */
    val stoppable get() = measuring || loading

    companion object {
        const val STOPPED_LOAD = "load"
        const val STOPPED_MEASURE = "measure"
    }
}
/** The status-line branch selected from one immutable engine snapshot. */
internal enum class EngineStatusKind {
    NETWORK_DENIED, UNREACHABLE, WAKING, MEASURING, PLANNING, LOADING,
    ERROR, STOPPED_MEASURE, STOPPED_LOAD, NO_MODEL, GENERATING, HIDDEN,
}

/** A result may update UI only while both its session and its request are still current. */
internal fun isCurrentEngineRequest(
    requestSession: Long,
    currentSession: Long,
    requestGeneration: Long,
    currentGeneration: Long,
): Boolean = requestSession == currentSession && requestGeneration == currentGeneration

/** A config snapshot may continue only while its session and request generation remain current. */
internal fun isCurrentConfigRequest(
    requestSession: Long,
    currentSession: Long,
    requestGeneration: Long,
    currentGeneration: Long,
): Boolean = requestSession == currentSession && requestGeneration == currentGeneration

/** A newer model-list request must not erase an earlier request to refresh parameters. */
internal fun shouldRefreshParamsAfterModelsRefresh(
    paramsAvailable: Boolean,
    refreshRequested: Boolean,
): Boolean = paramsAvailable || refreshRequested

/** A config change must trigger a fetch even before the first parameter snapshot exists. */
internal fun shouldRefreshParamsAfterConfigChange(
    paramsAvailable: Boolean,
    loadTargetChanged: Boolean,
): Boolean = !paramsAvailable || loadTargetChanged

/** A retry remains useful only while the same model session and config are active. */
internal fun isCurrentParamsRefreshContext(
    requestSession: Long,
    currentSession: Long,
    requestConfigGeneration: Long,
    currentConfigGeneration: Long,
): Boolean = requestSession == currentSession &&
    requestConfigGeneration == currentConfigGeneration

/** Parameter rows also belong to the configuration from which the server produced them. */
internal fun isCurrentParamsRequest(
    requestSession: Long,
    currentSession: Long,
    requestGeneration: Long,
    currentGeneration: Long,
    requestConfigGeneration: Long,
    currentConfigGeneration: Long,
): Boolean = isCurrentEngineRequest(
    requestSession, currentSession, requestGeneration, currentGeneration,
) && requestConfigGeneration == currentConfigGeneration

/** Keeps status precedence testable without composing UI or invoking any actions. */
internal fun EngineUi.statusKind(onChat: Boolean, chatHasVisibleWork: Boolean): EngineStatusKind {
    val current = info
    return when {
        !serverUp && networkDenied -> EngineStatusKind.NETWORK_DENIED
        !serverUp -> EngineStatusKind.UNREACHABLE
        current == null -> EngineStatusKind.WAKING
        measuring && current.state != "loading" -> EngineStatusKind.MEASURING
        current.state == "planning" -> EngineStatusKind.PLANNING
        current.state == "loading" -> EngineStatusKind.LOADING
        current.state == "error" -> EngineStatusKind.ERROR
        stopped == STOPPED_MEASURE -> EngineStatusKind.STOPPED_MEASURE
        stopped.isNotEmpty() -> EngineStatusKind.STOPPED_LOAD
        current.model == null -> EngineStatusKind.NO_MODEL
        current.generating && !(onChat && chatHasVisibleWork) -> EngineStatusKind.GENERATING
        else -> EngineStatusKind.HIDDEN
    }
}

/**
 * Applies one complete server state snapshot to the UI state. In particular, nullable telemetry
 * is replaced rather than retained from the preceding model session.
 */
internal fun EngineUi.withServerInfoSnapshot(info: ServerInfo, nowMillis: Long): EngineUi {
    val loadingNow = info.state == "loading" || info.state == "planning"
    val loadingBefore = this.info?.state == "loading" || this.info?.state == "planning"
    return copy(
        info = info,
        loadStartedAt = when {
            !loadingNow -> 0L
            info.loadElapsedS >= 0 -> nowMillis - (info.loadElapsedS * 1000).toLong()
            loadingBefore && loadStartedAt != 0L -> loadStartedAt
            else -> nowMillis // an older server: from its first event
        },
    )
}

/**
 * The one engine, as this app sees it: a StateFlow fed by the server's event stream, and the
 * calls the screens make. The server is a process of its own, a child that [EngineService] starts
 * and keeps; this object lives in the app's process, connects to loopback with the key that launch
 * was given, checks the server it reaches is that one, and keeps reconnecting, so a screen never
 * has to know whether the server is up, only what the state says.
 *
 * Nothing here knows an engine parameter by name beyond the two the chat itself needs: the
 * settings screen renders whatever `GET /api/params` describes.
 */
object Engine {
    private val _state = MutableStateFlow(EngineUi())
    val state: StateFlow<EngineUi> = _state.asStateFlow()

    private val scope = CoroutineScope(SupervisorJob() + Dispatchers.IO)
    // The client of the server this launch started, made once that server has said which port it
    // took: until then there is no client, so the key is never sent to a port the app only assumed.
    @Volatile private var client: Api? = null
    private val api: Api get() = client ?: throw ConnectException("the engine is not listening yet")
    @Volatile private var connector: Job? = null
    @Volatile private var idleUnload: Job? = null
    @Volatile private var paramsRefreshRetry: Job? = null
    @Volatile private var appContext: Context? = null

    // Each start of the server is a launch with its own number; what a process reports about itself
    // (its exit) counts only while it is still the current launch. A stop moves the number on, so
    // the exit of the server it stopped, which arrives seconds later, changes nothing.
    private val launches = AtomicLong(0)
    // Every ready model session has its own epoch. A transition out of ready, or to another
    // model/load instance, invalidates work started for the preceding session.
    private val sessionGeneration = AtomicLong(0)
    private val paramsGeneration = AtomicLong(0)
    private val modelsGeneration = AtomicLong(0)
    // Refresh intent survives when a concurrent, newer model-list request supersedes its caller.
    private val modelsParamsRefreshGeneration = AtomicLong(0)
    private val modelsParamsRefreshHandled = AtomicLong(0)
    private val planGeneration = AtomicLong(0)
    // Config SSE snapshots and mutation responses share one ordering guard.
    private val configGeneration = AtomicLong(0)
    @Volatile private var currentLaunch = 0L
    // The key the current launch's server was started with, for the client made once it listens.
    @Volatile private var launchKey = ""
    // Whether a server this app started should be up: between a stop and the next start the
    // connector waits, rather than reconnect to the process that is still on its way out.
    @Volatile private var serving = false
    // The model a restart found loaded, to load again once the next server is up: changing the
    // address or the key is not a person asking to unload. Cleared once used, or by a plain stop.
    @Volatile private var reloadAfterRestart: String? = null
    // When the engine was last started again after a crash: once a minute at most, so an engine that
    // dies as it starts stays down with its reason instead of starting over and over.
    @Volatile private var lastCrashRestart = 0L

    val current: EngineUi get() = _state.value

    /** Start the service (and so the server) if it is not running, and keep the state following it. */
    fun start(ctx: Context) {
        val app = attach(ctx)
        ContextCompat.startForegroundService(app, Intent(app, EngineService::class.java).setAction(EngineService.ACTION_START))
    }

    /** What follows the server from this process: the event stream. */
    @Synchronized
    private fun attach(ctx: Context): Context {
        val app = ctx.applicationContext
        appContext = app
        if (connector == null) connector = scope.launch { connectForever() }
        return app
    }

    /** Stop the server (and free the model). The next [start] brings it back. */
    fun stop(ctx: Context) {
        reloadAfterRestart = null
        val app = ctx.applicationContext
        app.startService(Intent(app, EngineService::class.java).setAction(EngineService.ACTION_STOP))
    }

    /**
     * Apply a changed sharing setting or key: the server is started again with the other address.
     * The service stops the running one and starts the next only once it has ended, so the two
     * never race for the port.
     */
    fun restart(ctx: Context) {
        reloadAfterRestart = _state.value.info?.takeIf { it.ready }?.model?.path ?: reloadAfterRestart
        val app = attach(ctx)
        ContextCompat.startForegroundService(app, Intent(app, EngineService::class.java).setAction(EngineService.ACTION_RESTART))
    }

    // ── what the service reports ──

    /** A server is about to start with [apiKey]: its launch number is returned. */
    @Synchronized
    internal fun serverStarting(share: Boolean, apiKey: String): Long {
        sessionGeneration.incrementAndGet()
        val launch = launches.incrementAndGet()
        currentLaunch = launch
        launchKey = apiKey
        client = null
        serving = true
        _state.update { it.copy(serverError = null, shared = share, port = null) }
        return launch
    }

    /** The server of [launch] listens on [port]: the client speaks to it from now on. */
    @Synchronized
    internal fun serverListening(launch: Long, port: Int) {
        if (launch != currentLaunch) return // a server already stopped or replaced
        client = Api(ServerProcess.baseUrl(port), launchKey) { diagnostic ->
            appContext?.let { EngineLog.recordApiFailure(it, diagnostic) }
        }
        _state.update { it.copy(port = port) }
    }

    @Synchronized
    internal fun serverStopping() {
        sessionGeneration.incrementAndGet()
        serving = false
        currentLaunch = launches.incrementAndGet()
        client = null
        _state.update { it.copy(serverUp = false, serverError = Words.t("engine.stopped"), info = null, port = null) }
    }

    /**
     * The server of [launch] ended. Returns whether the service should start a new one: after a crash
     * nobody asked for, so the engine is back for the next load or download without the person
     * having to find Start engine in Settings. The new server loads nothing by itself, and a load
     * that crashed it is not repeated: the plan's record already counts it against that device.
     */
    @Synchronized
    internal fun serverExited(launch: Long, code: Int, stderrTail: String): Boolean {
        if (launch != currentLaunch) return false // a server already stopped or replaced
        sessionGeneration.incrementAndGet()
        val why = if (code == 0) Words.t("engine.stopped") else Words.t("engine.processEnded", "code" to code)
        val tail = stderrTail.trim().takeLast(1500)
        val now = SystemClock.elapsedRealtime()
        val again = code != 0 && serving && (lastCrashRestart == 0L || now - lastCrashRestart > CRASH_RESTART_GAP_MS)
        if (again) lastCrashRestart = now
        _state.update {
            it.copy(
                serverUp = false,
                serverError = if (tail.isEmpty()) why else "$why\n$tail",
                info = null,
                crashNote = if (again) Words.t("engine.crashRestarted", "code" to code) else it.crashNote,
            )
        }
        return again
    }

    private const val CRASH_RESTART_GAP_MS = 60_000L

    // ── the event stream ──

    private suspend fun connectForever() {
        var backoffMs = 500L
        while (true) {
            // Nothing to reach until the server this launch started has said where it listens.
            val a = client
            if (!serving || a == null) {
                if (_state.value.serverUp) _state.update { it.copy(serverUp = false) }
                delay(if (serving) 100L else 500L)
                continue
            }
            try {
                if (!a.isOurs()) {
                    // Something answers on the port, and it is not the server this launch started.
                    // The server holds its port alone and wrote it once bound, so this is not
                    // expected; a conversation is still not handed to it.
                    if (a === client) {
                        _state.update {
                            it.copy(
                                serverUp = false,
                                info = null,
                                serverError = Words.t("engine.portConflict", "port" to it.port),
                            )
                        }
                    }
                    delay(5_000L)
                    continue
                }
                // Only while this launch is the one being served: after a stop or a restart the old
                // process can still send a ping or a state frame for the seconds it takes to end, and
                // one of those must not mark the engine up again or reach the screens.
                val current = { serving && a === client }
                a.events(
                    onEvent = { ev ->
                        if (current()) {
                            if (!_state.value.serverUp) {
                                _state.update { it.copy(serverUp = true, serverError = null, networkDenied = false) }
                                backoffMs = 500L
                                Chat.onServerUp()
                                scope.launch {
                                    refreshStatic()
                                    reloadAfterRestart?.let { path ->
                                        reloadAfterRestart = null
                                        if (_state.value.info?.state == "empty") load(path)
                                    }
                                }
                            }
                            onEvent(ev)
                        }
                    },
                    keepGoing = current,
                )
            } catch (c: CancellationException) {
                throw c
            } catch (_: ConnectException) {
                // A closed port: not up yet, or gone. Reconnecting below is the whole answer.
            } catch (_: SocketTimeoutException) {
                // The watchdog: two pings missed, the stream died without closing. Reconnect now.
                backoffMs = 500L
            } catch (t: Throwable) {
                if (isNetworkDenied(t)) {
                    // The raw "socket failed: EPERM" says nothing a person can act on, and a retry
                    // cannot succeed until the switch is turned back on: keep polling, slowly.
                    _state.update { it.copy(serverError = NETWORK_DENIED, networkDenied = true) }
                    backoffMs = 5_000L
                } else {
                    // Anything else (a key, a policy, a broken stream) is what a person needs to read.
                    val why = t.message?.takeIf { it.isNotBlank() } ?: t.javaClass.simpleName
                    _state.update { it.copy(serverError = Words.t("engine.notReachable", "reason" to why), networkDenied = false) }
                }
            }
            if (_state.value.serverUp) _state.update { it.copy(serverUp = false) }
            delay(backoffMs)
            backoffMs = (backoffMs * 2).coerceAtMost(5_000L)
        }
    }

    /** What does not travel on the stream: the parameter table, the config and the models. */
    private suspend fun refreshStatic() {
        val configSession = sessionGeneration.get()
        val configRequest = configGeneration.incrementAndGet()
        var configApplied = false
        catching { ConfigState.of(api.config()) }.onSuccess { c ->
            if (configSession == sessionGeneration.get() && configRequest == configGeneration.get()) {
                _state.update { it.copy(config = c) }
                configApplied = true
            }
        }
        // A newer reconnect, config event or model-session transition owns the refresh now.
        // Do not let this stale continuation supersede its model-list request generation.
        if (!isCurrentConfigRequest(
            configSession, sessionGeneration.get(), configRequest, configGeneration.get(),
        )) {
            refreshPlan()
            return
        }
        // Parameters depend on the config snapshot; do not fetch against an old one after a
        // failed current config request. A current config event owns the next parameter refresh.
        refreshModels(refreshParamsAfter = configApplied, allowParamsRefresh = configApplied)
        refreshPlan()
    }

    /** The parameter table. Its rows that name a file list the ones found for the model in use, so it is
     *  read again when the model or the files on the phone change. */
    private suspend fun refreshParams(): Boolean {
        val session = sessionGeneration.get()
        val request = paramsGeneration.incrementAndGet()
        val configRequest = configGeneration.get()
        return withContext(Dispatchers.IO) {
            var applied = false
            catching { ParamSpec.parse(api.params()) }.onSuccess { p ->
                if (isCurrentParamsRequest(
                    session, sessionGeneration.get(), request, paramsGeneration.get(),
                    configRequest, configGeneration.get(),
                )) {
                    _state.update { it.copy(params = p) }
                    applied = true
                }
            }
            applied
        }
    }

    /**
     * Retry a failed parameter fetch while its model session and config remain current. Backoff
     * is capped so a transient network failure recovers without waiting for another SSE event.
     */
    private suspend fun refreshParamsWithRetry(): Boolean {
        val session = sessionGeneration.get()
        val configRequest = configGeneration.get()
        var backoffMs = 1_000L
        while (isCurrentParamsRefreshContext(
            session, sessionGeneration.get(), configRequest, configGeneration.get(),
        )) {
            if (refreshParams()) {
                modelsParamsRefreshHandled.updateAndGet { handled ->
                    maxOf(handled, modelsParamsRefreshGeneration.get())
                }
                return true
            }
            if (!isCurrentParamsRefreshContext(
                session, sessionGeneration.get(), configRequest, configGeneration.get(),
            )) return false
            delay(backoffMs)
            backoffMs = (backoffMs * 2L).coerceAtMost(15_000L)
        }
        return false
    }

    /** Coalesce retries from config, reconnect and model-list refreshes into one current job. */
    @Synchronized
    private fun scheduleParamsRefreshRetry() {
        paramsRefreshRetry?.cancel()
        paramsRefreshRetry = scope.launch { refreshParamsWithRetry() }
    }

    /** A new or ended model session must not retain a retry owned by the previous one. */
    @Synchronized
    private fun cancelParamsRefreshRetry() {
        paramsRefreshRetry?.cancel()
        paramsRefreshRetry = null
    }

    /** Do not let a completed older fetch cancel a retry scheduled for a newer config. */
    @Synchronized
    private fun cancelParamsRefreshRetryIfCurrent(session: Long, configRequest: Long) {
        if (!isCurrentParamsRefreshContext(
            session, sessionGeneration.get(), configRequest, configGeneration.get(),
        )) return
        paramsRefreshRetry?.cancel()
        paramsRefreshRetry = null
    }

    suspend fun refreshModels(
        refreshParamsAfter: Boolean = _state.value.params != null,
        allowParamsRefresh: Boolean = true,
    ) {
        if (refreshParamsAfter) modelsParamsRefreshGeneration.incrementAndGet()
        val session = sessionGeneration.get()
        val request = modelsGeneration.incrementAndGet()
        withContext(Dispatchers.IO) {
            catching { ModelsList.of(api.models()) }.onSuccess { m ->
                if (isCurrentEngineRequest(session, sessionGeneration.get(), request, modelsGeneration.get())) {
                    _state.update { it.copy(models = m) }
                }
            }
        }
        val refreshIntent = modelsParamsRefreshGeneration.get()
        val refreshRequested = refreshIntent > modelsParamsRefreshHandled.get()
        if (allowParamsRefresh &&
            shouldRefreshParamsAfterModelsRefresh(_state.value.params != null, refreshRequested) &&
            isCurrentEngineRequest(session, sessionGeneration.get(), request, modelsGeneration.get())) {
            // A failed or superseded fetch does not consume the pending refresh intent.
            val paramsConfigRequest = configGeneration.get()
            if (refreshParams()) {
                modelsParamsRefreshHandled.updateAndGet { handled -> maxOf(handled, refreshIntent) }
                cancelParamsRefreshRetryIfCurrent(session, paramsConfigRequest)
            } else {
                scheduleParamsRefreshRetry()
            }
        }
    }

    private fun onEvent(ev: SseEvent) {
        val o = runCatching { JSONObject(ev.data) }.getOrNull() ?: return
        when (ev.event) {
            "state" -> {
                val info = ServerInfo.of(o)
                val before = _state.value.info
                if (before?.state != info.state || (info.state == "error" && before.error != info.error)) {
                    val elapsedMs = if (info.loadElapsedS >= 0) (info.loadElapsedS * 1000).toLong() else -1L
                    appContext?.let { context ->
                        EngineLog.recordModelState(
                            context,
                            info.state,
                            elapsedMs,
                            info.ramTotalMib,
                            info.ramAvailableMib,
                            info.cpuThreads,
                            if (info.state == "error") ModelLoadHint.categoryForError(info.error) else null,
                        )
                    }
                }
                val sessionChanged = if (info.ready) {
                    before?.let {
                        !it.ready || it.model?.path != info.model?.path || it.model?.loadS != info.model?.loadS
                    } ?: true
                } else {
                    before?.ready == true
                }
                if (sessionChanged) sessionGeneration.incrementAndGet()
                if (sessionChanged) cancelParamsRefreshRetry()

                val loadingNow = info.state == "loading" || info.state == "planning"
                val loadingBefore = before?.state == "loading" || before?.state == "planning"
                // A load or measurement that begins clears what the last Stop said; one that ends after
                // a Stop ended by it where the engine is empty again (a load that won the race opens as
                // usual). A measurement this app asked for settles when its answer comes (measurePlan).
                if (loadingNow && !loadingBefore) _state.update { it.copy(stopped = "", starts = it.starts + 1) }
                else if (!loadingNow && !_state.value.measuring) settleStop(info.state == "empty")
                _state.update {
                    val snapshot = it.withServerInfoSnapshot(info, System.currentTimeMillis())
                    if (sessionChanged) snapshot.copy(measuring = false, planProgress = null) else snapshot
                }
                if (info.ready && (before?.model?.path != info.model?.path || before?.model?.loadS != info.model?.loadS)) {
                    // A new session: the models list may have changed.
                    scope.launch { refreshModels(refreshParamsAfter = true) }
                    // A new session runs a plan of its own (an auto load's, or the settings as they were).
                    refreshPlan()
                }
                if (info.generating) {
                    cancelIdleUnload()
                } else if (info.ready) {
                    scheduleIdleUnload()
                }
            }
            "config" -> {
                val before = _state.value
                val c = ConfigState.of(o)
                configGeneration.incrementAndGet()
                val loadTargetChanged = before.params?.let {
                    loadTarget(it, c) != loadTarget(it, before.config)
                } ?: false
                _state.update {
                    // Never leave controls from the previous load target visible while its
                    // replacement parameter table is being fetched (or if that fetch fails).
                    it.copy(config = c, params = if (loadTargetChanged) null else it.params)
                }
                if (shouldRefreshParamsAfterConfigChange(before.params != null, loadTargetChanged)) {
                    scheduleParamsRefreshRetry()
                }
            }
            "token" -> {
                val t = _state.value.live.copy().applyToken(o)
                // The threads the figures are read against belong to the session that produced them.
                _state.value.info?.model?.let { m ->
                    t.computeThreads = m.computeThreads
                    t.busyThreads = m.busyThreads
                }
                if (t.step <= 1) t.avgTokensPerSecond = -1.0
                // The server reads the CPU's sensors where the platform has them (`cpu_temp_c`).
                val temp = o.optDouble("cpu_temp_c", Double.NaN).takeIf { it > 0 }
                _state.update { it.copy(live = t, cpuTempC = temp ?: it.cpuTempC) }
            }
            "done" -> {
                val t = _state.value.live.copy().applyDone(o)
                _state.update { it.copy(live = t, lastDone = o, turnsDone = it.turnsDone + 1) }
                Chat.onTurnDone(o, _state.value.info?.model?.nCtx ?: 0, choosing = Decisions.state.value?.running == true)
                // A finished turn is a new measurement beside the plan the model runs with.
                if (_state.value.info?.model != null) refreshPlan()
            }
            "discover" -> _state.update { it.copy(discoverSeq = it.discoverSeq + 1) }
            "plan_progress" -> {
                val step = o.optString("step")
                val p = if (step.isEmpty() || step == "done") null
                else PlanProgress(step, o.optString("label").ifEmpty { step }, o.optInt("index"), o.optInt("count"))
                // A measurement with a model loaded leaves the state ready: its first stage is its start.
                _state.update { it.copy(planProgress = p, starts = if (p != null && it.planProgress == null) it.starts + 1 else it.starts) }
            }
            // The conversations travel on the same stream (docs/agent.md).
            "conversation", "item", "delta", "prefill" -> Chat.onEvent(ev.event, o)
            else -> {} // downloads are the app's own, not the server's
        }
    }

    /** The live panel starts from zero at each generation. */
    fun resetLive() {
        _state.update { it.copy(live = Telemetry(), lastDone = null) }
    }

    // ── calls ──

    /** A load the person stopped is no failure: the status line says it was stopped. */
    suspend fun load(modelPath: String?): Result<Unit> = call {
        cancelIdleUnload()
        _state.update { it.copy(crashNote = null) }
        try {
            api.load(modelPath)
        } catch (e: ApiException) {
            if (e.code != ApiException.CODE_STOPPED) throw e
        }
    }

    /**
     * Stop the measurement or the load under way (`POST /api/cancel`, which reaches both): the engine
     * ends it at its next boundary and goes back to where it was, and the screens say it was stopped.
     */
    fun stopLoad() {
        val s = _state.value
        if (s.stopping || !s.stoppable) return
        stopAsked = if (s.measuring && s.info?.state != "loading") EngineUi.STOPPED_MEASURE else EngineUi.STOPPED_LOAD
        _state.update { it.copy(stopping = true) }
        scope.launch {
            // Not reached: the next state says whether anything stopped, and Stop can be pressed again.
            catching { api.cancel() }.onFailure {
                stopAsked = ""
                _state.update { it.copy(stopping = false) }
            }
        }
    }

    fun dismissStopped() = _state.update { it.copy(stopped = "") }

    /** What Stop was asked of, until the engine says how it ended. */
    @Volatile private var stopAsked = ""

    /** The work Stop was asked of has ended: said as stopped only where it ended without its result. */
    private fun settleStop(byStop: Boolean) {
        val asked = stopAsked
        if (asked.isEmpty()) return
        stopAsked = ""
        _state.update { it.copy(stopping = false, stopped = if (byStop) asked else it.stopped) }
    }

    suspend fun unload(): Result<Unit> = call { api.unload() }
    suspend fun cancel(): Result<Unit> = call { api.cancel() }

    suspend fun setConfig(values: Map<String, Any?>, reset: List<String> = emptyList()): Result<ConfigState> {
        val session = sessionGeneration.get()
        val request = configGeneration.incrementAndGet()
        return withContext(Dispatchers.IO) {
            catching {
                val v = JSONObject()
                for ((k, x) in values) v.put(k, x)
                ConfigState.of(api.updateConfig(v, reset)).also { c ->
                    if (session == sessionGeneration.get() && request == configGeneration.get()) _state.update { it.copy(config = c) }
                }
            }
        }
    }

    suspend fun setAutoPlan(on: Boolean): Result<ConfigState> {
        val session = sessionGeneration.get()
        val request = configGeneration.incrementAndGet()
        return withContext(Dispatchers.IO) {
            catching {
                ConfigState.of(api.updateConfig(JSONObject(), emptyList(), on)).also { c ->
                    if (session == sessionGeneration.get() && request == configGeneration.get()) _state.update { it.copy(config = c) }
                }
            }
        }
    }

    /** The plan in force or the last one held (never a measurement), or a new measurement. */
    /** The plan held, without measuring; skipped while a measurement runs, which answers instead. */
    fun refreshPlan() {
        if (_state.value.measuring) return
        val session = sessionGeneration.get()
        val request = planGeneration.incrementAndGet()
        scope.launch {
            catching { PlanResult.of(api.plan(measure = false)) }
                .onSuccess { p ->
                    if (isCurrentEngineRequest(session, sessionGeneration.get(), request, planGeneration.get())) {
                        appContext?.let { EngineLog.recordPlanDiagnostics(it, p) }
                        _state.update { it.copy(plan = p, planError = "") }
                    }
                }
                .onFailure { e ->
                    if (isCurrentEngineRequest(session, sessionGeneration.get(), request, planGeneration.get())) {
                        _state.update { it.copy(planError = e.message?.takeIf(String::isNotBlank) ?: Words.t("plan.error.unavailable")) }
                    }
                }
        }
    }

    /** Measure the phone for the chosen model: the probes run, and the plan shown is the new one. */
    fun measurePlan() {
        if (_state.value.measuring) return
        val session = sessionGeneration.get()
        val request = planGeneration.incrementAndGet()
        _state.update { it.copy(measuring = true, planError = "", stopped = "", starts = it.starts + 1) }
        scope.launch {
            var cancelled = false
            catching { PlanResult.of(api.plan(measure = true)) }
                // A stopped measurement kept nothing: the plan shown stays the one held before it.
                .onSuccess { p ->
                    cancelled = p.available && p.cancelled
                    if (!cancelled && isCurrentEngineRequest(session, sessionGeneration.get(), request, planGeneration.get())) {
                        appContext?.let { EngineLog.recordPlanDiagnostics(it, p) }
                        _state.update { it.copy(plan = p, planError = "") }
                    }
                }
                .onFailure { e ->
                    if (isCurrentEngineRequest(session, sessionGeneration.get(), request, planGeneration.get())) {
                        _state.update { it.copy(planError = e.message?.takeIf(String::isNotBlank) ?: Words.t("plan.error.unavailable")) }
                    }
                }
            if (isCurrentEngineRequest(session, sessionGeneration.get(), request, planGeneration.get())) {
                _state.update { it.copy(measuring = false, planProgress = null) }
                settleStop(cancelled)
            }
        }
    }

    /**
     * The plan into the settings; with [load], the model opened on it when the server says it must be.
     * A load the person stopped is no failure (the status line says so): the plan was applied, and
     * the configuration is read again to show it.
     */
    suspend fun applyPlan(load: Boolean = false): Result<ConfigState> {
        val session = sessionGeneration.get()
        val request = configGeneration.incrementAndGet()
        return withContext(Dispatchers.IO) {
            catching {
                if (load) {
                    cancelIdleUnload()
                    _state.update { it.copy(crashNote = null) }
                }
                val raw = try {
                    api.applyPlan(load)
                } catch (e: ApiException) {
                    if (!load || e.code != ApiException.CODE_STOPPED) throw e
                    api.config()
                }
                ConfigState.of(raw).also { c ->
                    if (session == sessionGeneration.get() && request == configGeneration.get()) _state.update { it.copy(config = c) }
                }
            }
        }
    }

    /** Uses a companion file that is used only where it is chosen, or stops using it: the next load reads it. */
    suspend fun toggleCompanion(m: LocalModel): Result<Unit> =
        (if (m.chosen) setConfig(emptyMap(), listOf(m.settingKey)) else setConfig(mapOf(m.settingKey to m.path))).map { refreshModels() }

    // ── a model from a Hugging Face repository (data/HfRepo.kt) ──
    suspend fun hfSearch(query: String, token: String): Result<HfSearch> = withContext(Dispatchers.IO) {
        catching { HfSearch.of(api.hfSearch(hfSearchBody(query, token))) }
    }

    suspend fun hfModels(repo: String, token: String): Result<HfModels> = withContext(Dispatchers.IO) {
        catching { HfModels.of(api.hfModels(hfRequestBody(repo, token = token))) }
    }

    suspend fun hfInspect(repo: String, name: String, token: String, projector: Boolean): Result<HfFacts> = withContext(Dispatchers.IO) {
        catching { HfFacts.of(api.hfInspect(hfRequestBody(repo, name, token, projector))) }
    }

    /** The server's check of a catalog entry on this phone (data/ModelCheck.kt). */
    suspend fun inspectEntry(id: String): Result<ModelCheck> = withContext(Dispatchers.IO) {
        catching { ModelCheck.of(api.inspectEntry(id)) }
    }

    /** The models the server found at its sources (`GET /api/discover`, data/Advisor.kt). */
    suspend fun discover(): Result<List<DiscoveredModel>> = withContext(Dispatchers.IO) {
        catching { DiscoveredModel.list(api.discover()) }
    }

    /**
     * A discovered model as a catalog entry at the commit it was found at, as the variant [name] (the
     * one the check picked); answers its id, for the download every entry gets. Without a projector: the
     * size and the speed its row shows are the model's alone.
     */
    suspend fun discoverAdd(m: DiscoveredModel, name: String): Result<String> = hfAdd("${m.repo}/tree/${m.revision}", name, "", projector = false)

    /** Adds the model to the catalog and answers its id; the models list is refreshed so the entry shows. */
    suspend fun hfAdd(repo: String, name: String, token: String, projector: Boolean = true): Result<String> = withContext(Dispatchers.IO) {
        catching { api.hfAdd(hfRequestBody(repo, name, token, projector)).getString("id") }.also { refreshModels() }
    }

    /**
     * A direct link to a gguf, made a catalog entry by the server (`POST /api/models/url`): the
     * entry is answered from the refreshed list, for the app to download its `files` as it does
     * every entry's.
     */
    suspend fun addUrl(url: String): Result<CatalogEntry> = withContext(Dispatchers.IO) {
        catching {
            val id = api.addUrl(url.trim()).getString("id")
            refreshModels()
            _state.value.models?.catalog?.firstOrNull { it.id == id } ?: error("the server made entry $id but does not list it")
        }
    }

    /** The release feed, read by the server when a person taps the button (docs/screens.md, "Updates"). */
    suspend fun checkUpdate(): Result<UpdateInfo> = withContext(Dispatchers.IO) { catching { UpdateInfo.of(api.update()) } }

    /** A model in the server's models directory, deleted by the server by its listed name (every file of a set). */
    suspend fun deleteLocal(name: String): Result<Unit> = withContext(Dispatchers.IO) {
        catching { api.deleteLocal(name); Unit }.also { refreshModels() }
    }

    suspend fun removeAdded(id: String): Result<Unit> = withContext(Dispatchers.IO) {
        catching { api.removeAdded(id); Unit }.also { refreshModels() }
    }

    /**
     * Delete the partial files a stopped catalog download left. The server does it, by catalog id:
     * it knows which files the entry names and deletes only those, inside the models directory.
     */
    suspend fun deletePartial(id: String): Result<Unit> = withContext(Dispatchers.IO) {
        catching { api.deletePartial(id); Unit }.also { refreshModels() }
    }

    /** The system prompt of conversation [id] as the server sends it (#625). */
    suspend fun systemPrompt(id: String): Result<SystemPrompt> = withContext(Dispatchers.IO) {
        catching { SystemPrompt.of(api.systemPrompt(id)) }
    }

    /**
     * The client for a chat stream: the chat runs it on its own thread and owns the connection.
     * Throws a ConnectException while no server of this app listens, as a closed port would.
     */
    fun api(): Api = api

    private suspend fun call(block: () -> Unit): Result<Unit> = withContext(Dispatchers.IO) { catching(block) }

    // ── idle unload: a loaded model holds model-sized memory, and a phone has other things to do ──

    private fun scheduleIdleUnload() {
        cancelIdleUnload()
        idleUnload = scope.launch {
            delay(AppPrefs.IDLE_UNLOAD_MINUTES * 60_000L)
            val s = _state.value
            if (s.ready && !s.generating) catching { api.unload() }
        }
    }

    private fun cancelIdleUnload() {
        idleUnload?.cancel()
        idleUnload = null
    }
}

/**
 * [runCatching] that lets cancellation through: a coroutine that was cancelled must stop, not read
 * its cancellation as a failed call and carry on.
 */
internal inline fun <T> catching(block: () -> T): Result<T> = try {
    Result.success(block())
} catch (c: CancellationException) {
    throw c
} catch (t: Throwable) {
    Result.failure(t)
}
