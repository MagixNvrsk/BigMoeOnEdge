package io.bigmoeonedge.app.data

import android.content.Context
import android.content.Intent
import androidx.core.content.FileProvider
import java.io.File
import io.bigmoeonedge.app.engine.PlanResult
import java.io.FileWriter
import java.util.Locale

/**
 * The engine's own log, kept in a file as the server writes it, for a report.
 *
 * The app shows the last lines when the server exits, but those live in memory: when the phone
 * itself goes down while a model loads, nothing of what the engine said is left, and the metrics
 * CSV is only written once a model has loaded. So every line the server writes to stderr is also
 * appended here and flushed, and the previous start's file is kept beside it: the start after a
 * failure is usually the one that comes next, and it must not overwrite what it would explain.
 * Only the engine's own lines: its plan, its memory figures, the model and device it ran on.
 */
object EngineLog {
    private const val DIR = "logs"
    private const val NAME = "engine.log"
    private const val PREVIOUS = "engine.1.log"
    private const val APP_NAME = "app.log"
    private const val APP_PREVIOUS = "app.1.log"
    private const val MAX_APP_LOG_BYTES = 128 * 1024L
    private const val API_FAILURE_REPEAT_MS = 15_000L
    private val recentApiFailures = mutableMapOf<String, Long>()
    private var lastModelState = ""
    private var lastPlanSignature = ""

    private fun dir(ctx: Context): File? = ctx.getExternalFilesDir(null)?.let { File(it, DIR) }

    /** Move the last start's log aside and open a fresh one, or null where there is no storage. */
    @Synchronized
    fun open(ctx: Context): FileWriter? {
        val d = dir(ctx) ?: return null
        if (!d.isDirectory && !d.mkdirs()) return null
        recentApiFailures.clear()
        lastModelState = ""
        lastPlanSignature = ""
        rotate(File(d, APP_NAME), File(d, APP_PREVIOUS))
        val cur = File(d, NAME)
        if (cur.length() > 0) {
            File(d, PREVIOUS).delete()
            cur.renameTo(File(d, PREVIOUS))
        }
        return runCatching { FileWriter(cur) }.getOrNull()
    }

    /**
     * Preserve failures that happen before the native process starts (when there is no stderr
     * stream to collect). Do not include process arguments: they contain the private API key.
     */
    fun recordStartFailure(ctx: Context, error: Throwable) {
        val d = dir(ctx) ?: return
        if (!d.isDirectory && !d.mkdirs()) return
        val file = File(d, NAME)
        if (file.length() > 0) {
            File(d, PREVIOUS).delete()
            file.renameTo(File(d, PREVIOUS))
        }
        runCatching {
            file.appendText(buildString {
                append("\n[app] Could not start the engine process\n")
                append(error.javaClass.simpleName)
                error.message?.takeIf { it.isNotBlank() }?.let { append(": ").append(it) }
                append('\n')
                val trace = java.io.StringWriter()
                error.printStackTrace(java.io.PrintWriter(trace))
                append(trace.toString())
                append('\n')
            })
        }
    }

    /** Append redacted HTTP failures; identical reconnect errors are throttled. */
    @Synchronized
    fun recordApiFailure(ctx: Context, diagnostic: String) {
        val d = dir(ctx) ?: return
        if (!d.isDirectory && !d.mkdirs()) return
        val now = android.os.SystemClock.elapsedRealtime()
        val previous = recentApiFailures[diagnostic]
        if (previous != null && now - previous < API_FAILURE_REPEAT_MS) return
        recentApiFailures[diagnostic] = now
        if (recentApiFailures.size > 64) recentApiFailures.clear()
        val current = File(d, APP_NAME)
        if (current.length() >= MAX_APP_LOG_BYTES) rotate(current, File(d, APP_PREVIOUS))
        runCatching {
            current.appendText("[" + java.time.Instant.now() + "] " + diagnostic.take(500) + "\n")
        }
    }

    /**
     * Record a model lifecycle transition without model names, paths, raw server errors or device
     * identifiers. RAM values come from the server's host report and are not GPU/VRAM figures.
     */
    @Synchronized
    fun recordModelState(
        ctx: Context, state: String, elapsedMs: Long, hostRamTotalMib: Long,
        hostRamAvailableMib: Long, cpuThreads: Int, failureCategory: String?,
    ) {
        val safeState = state.takeIf { it in setOf("empty", "planning", "loading", "ready", "error") } ?: "other"
        val safeCategory = failureCategory?.takeIf {
            it in setOf("metadata", "streaming", "projector", "experts", "memory", "device_open", "device_missing")
        }
        val signature = "$safeState|${safeCategory.orEmpty()}"
        if (signature == lastModelState) return
        lastModelState = signature
        val d = dir(ctx) ?: return
        if (!d.isDirectory && !d.mkdirs()) return
        val current = File(d, APP_NAME)
        val fields = buildList {
            add("model state=$safeState")
            if (elapsedMs >= 0) add("elapsed_ms=$elapsedMs")
            if (hostRamTotalMib > 0) add("host_ram_total_mib=$hostRamTotalMib")
            if (hostRamAvailableMib > 0) add("host_ram_available_mib=$hostRamAvailableMib")
            if (cpuThreads > 0) add("cpu_threads=$cpuThreads")
            safeCategory?.let { add("failure_category=$it") }
        }
        if (current.length() >= MAX_APP_LOG_BYTES) rotate(current, File(d, APP_PREVIOUS))
        runCatching { current.appendText("[${java.time.Instant.now()}] ${fields.joinToString(" ")}\n") }
    }

    /**
     * Record only aggregate planner outcomes. Device names, model paths, raw explanations and
     * backend-specific identifiers are deliberately excluded. Pool figures are planner budgets,
     * not a claim about physically free VRAM.
     */
    @Synchronized
    fun recordPlanDiagnostics(ctx: Context, plan: PlanResult) {
        if (!plan.available || plan.error.isNotEmpty() || plan.none) return
        val backends = plan.devices.groupingBy { plannerBackendCode(it.backend) }.eachCount().toSortedMap()
        val statuses = plan.devices.groupingBy {
            it.status.takeIf { status -> status in setOf("used", "refused", "unusable", "unused") } ?: "other"
        }.eachCount().toSortedMap()
        val kinds = plan.devices.groupingBy {
            it.kind.takeIf { kind -> kind in setOf("cpu", "card", "shared") } ?: "other"
        }.eachCount().toSortedMap()
        val reasons = plan.devices.groupingBy { plannerReasonCode(it.whyCode) }.eachCount().toSortedMap()
        val uses = plan.devices.flatMap { it.uses }
            .map { plannerUseCode(it) }
            .filter { it != "other" }
            .groupingBy { it }.eachCount().toSortedMap()
        val hostPool = plan.pools.filter { it.name == "host" }
        val acceleratorPools = plan.pools.filter { it.name.isNotEmpty() && it.name != "host" }
        fun mib(bytes: Long): Long = (bytes.coerceAtLeast(0) / 1_048_576L)
        val fields = buildList {
            add("planner devices=${plan.devices.size}")
            if (backends.isNotEmpty()) add("backends=" + backends.entries.joinToString(",") { "${it.key}:${it.value}" })
            if (statuses.isNotEmpty()) add("device_status=" + statuses.entries.joinToString(",") { "${it.key}:${it.value}" })
            if (kinds.isNotEmpty()) add("device_kinds=" + kinds.entries.joinToString(",") { "${it.key}:${it.value}" })
            if (reasons.isNotEmpty()) add("device_reasons=" + reasons.entries.joinToString(",") { "${it.key}:${it.value}" })
            if (uses.isNotEmpty()) add("device_uses=" + uses.entries.joinToString(",") { "${it.key}:${it.value}" })
            add("host_pools=${hostPool.size}")
            add("accelerator_pools=${acceleratorPools.size}")
            val hostCap = hostPool.sumOf { it.capBytes.coerceAtLeast(0) }
            val hostHeld = hostPool.sumOf { it.heldBytes.coerceAtLeast(0) }
            val accelCap = acceleratorPools.sumOf { it.capBytes.coerceAtLeast(0) }
            val accelHeld = acceleratorPools.sumOf { it.heldBytes.coerceAtLeast(0) }
            if (hostCap > 0) add("host_pool_cap_mib=${mib(hostCap)}")
            if (hostHeld > 0) add("host_pool_held_mib=${mib(hostHeld)}")
            if (accelCap > 0) add("accelerator_pool_cap_mib=${mib(accelCap)}")
            if (accelHeld > 0) add("accelerator_pool_held_mib=${mib(accelHeld)}")
        }
        val signature = fields.joinToString(" ")
        if (signature == lastPlanSignature) return
        lastPlanSignature = signature
        appendAppLine(ctx, signature)
    }

    @Synchronized
    private fun appendAppLine(ctx: Context, line: String) {
        val d = dir(ctx) ?: return
        if (!d.isDirectory && !d.mkdirs()) return
        val current = File(d, APP_NAME)
        val record = "[${java.time.Instant.now()}] ${line.take(1_000)}\n"
        if (current.length() + record.toByteArray().size > MAX_APP_LOG_BYTES) rotate(current, File(d, APP_PREVIOUS))
        runCatching { current.appendText(record) }
    }
    private fun rotate(current: File, previous: File) {
        if (current.length() <= 0) return
        previous.delete()
        current.renameTo(previous)
    }

    /** The logs there are to share, the current start's first. */
    fun files(ctx: Context): List<File> {
        val d = dir(ctx) ?: return emptyList()
        return listOf(File(d, NAME), File(d, PREVIOUS), File(d, APP_NAME), File(d, APP_PREVIOUS)).filter { it.length() > 0 }
    }

    /** Hand the logs to another app as content:// URIs (see the FileProvider in the manifest). */
    fun share(ctx: Context, chooserTitle: String) {
        val uris = ArrayList(files(ctx).map { FileProvider.getUriForFile(ctx, "${ctx.packageName}.fileprovider", it) })
        if (uris.isEmpty()) return
        val intent = Intent(if (uris.size == 1) Intent.ACTION_SEND else Intent.ACTION_SEND_MULTIPLE).apply {
            type = "text/plain"
            if (uris.size == 1) putExtra(Intent.EXTRA_STREAM, uris[0]) else putParcelableArrayListExtra(Intent.EXTRA_STREAM, uris)
            addFlags(Intent.FLAG_GRANT_READ_URI_PERMISSION)
        }
        runCatching { ctx.startActivity(Intent.createChooser(intent, chooserTitle).addFlags(Intent.FLAG_ACTIVITY_NEW_TASK)) }
    }
}

/** Whitelist backend labels so driver/device strings cannot enter the diagnostic file. */
internal fun plannerBackendCode(value: String): String = when (value.lowercase(Locale.ROOT)) {
    "cpu" -> "cpu"
    "cuda" -> "cuda"
    "vulkan" -> "vulkan"
    "metal" -> "metal"
    "opencl" -> "opencl"
    "sycl" -> "sycl"
    "webgpu" -> "webgpu"
    else -> "other"
}

/** Whitelist planner reason codes; never persist the associated free-form explanation. */
internal fun plannerReasonCode(value: String): String = value.takeIf {
    it in setOf(
        "host", "whole_model", "unusable_probe", "unusable_reason",
        "prompt_same_results", "layers_and_prompt", "layers", "refused",
        "not_measured", "prompt_follows_layers", "armed_for_prompt",
    )
} ?: "other"

/** Keep only the planner's stable work-phase labels. */
internal fun plannerUseCode(value: String): String = value.takeIf {
    it in setOf("layers", "prompt", "tokens")
} ?: "other"
