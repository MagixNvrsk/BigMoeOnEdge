package io.bigmoeonedge.app.engine

import java.math.BigDecimal
import java.math.MathContext
import java.util.Locale

/**
 * The Plan screen's figures, worked out from what `GET /api/plan` and the parameter table say:
 * decode expected against measured, the cache hit rate credited against measured, the memory held
 * against what the process may hold, and what Apply changed. Nothing here names a
 * device or a knob, and the comparison of measured against expected is the server's words
 * (`speed_check`), never worked out here. Same rules as the web UI (ui/src/lib/plan.ts).
 */
/** A decode rate as a person reads it: one decimal, or two significant digits where one decimal would read 0.0. */
fun rateText(tokS: Double): String = when {
    !tokS.isFinite() || tokS <= 0 -> "-"
    tokS >= 0.1 -> String.format(Locale.US, "%.1f", tokS)
    else -> significant(tokS)
}

private fun significant(v: Double): String = BigDecimal.valueOf(v).round(MathContext(2)).toPlainString()

data class PlanFigures(
    val predictedTokS: Double?,
    val measuredTokS: Double?,
    /** Measured against predicted, in the server's words; null unless the loaded model runs this plan. */
    val speedCheck: SpeedCheck?,
    /** The hit rate the cost model credited the cache with, and the one the last turn measured. */
    val creditedHitPct: Double?,
    val measuredHitPct: Double?,
    /** The pool of what this process may hold, when the plan charged one. */
    val heldBytes: Long?,
    val capBytes: Long?,
    /** The storage's measured read rate in GB/s (decimal, as a drive's rate is sold), null unmeasured. */
    val storageGbs: Double? = null,
)

fun planFigures(p: PlanResult): PlanFigures {
    val ps = p.predictedSPerToken.takeIf { it > 0 }
    val ms = p.measured?.sPerToken?.takeIf { it > 0 }
    val host = p.pools.firstOrNull { it.name == "host" } ?: p.pools.firstOrNull()
    return PlanFigures(
        predictedTokS = ps?.let { 1 / it },
        measuredTokS = ms?.let { 1 / it },
        speedCheck = p.speedCheck,
        creditedHitPct = p.predictedHitPct.takeIf { it >= 0 },
        measuredHitPct = p.measured?.cacheHitPct?.takeIf { it >= 0 },
        heldBytes = host?.takeIf { it.capBytes > 0 }?.heldBytes,
        capBytes = host?.capBytes?.takeIf { it > 0 },
        storageGbs = p.host?.storageMibs?.takeIf { it > 0 }?.let { it * 1048576 / 1e9 },
    )
}

/** One row Apply changed: its settings label (the key where the table has no row for it), from and to. */
data class AppliedChange(val key: String, val label: String, val from: String, val to: String)

/** A value as a person reads it: a special value by its name, a choice by its label, a number with its unit. */
fun shownValue(spec: ParamSpec?, v: Any?): String {
    // An empty value is the setting cleared to its default: said in words, not as a blank. Same rule as the web UI.
    if (v == null || v == "") return "not set"
    val named = spec?.specialLabel(v)
    val choice = spec?.choices?.firstOrNull { it.first == paramValueText(v) }?.second
    // A switch reads on or off, as its toggle does, never as the wire's true or false.
    val text = named ?: choice ?: if (v is Boolean) (if (v) "on" else "off") else paramValueText(v)
    return if (spec?.unit != null && v is Number && named == null) "$text ${spec.unit}" else text
}

/** What applying a plan changed, row by row in table order (keys the table lacks after), worded from the table. */
fun appliedChanges(before: Map<String, Any?>, after: Map<String, Any?>, params: List<ParamSpec>): List<AppliedChange> {
    val known = params.map { it.key }.toSet()
    val keys = params.map { it.key } + after.keys.filter { it !in known }
    return keys.filter { it in after && !sameValue(before[it], after[it]) }.map { key ->
        val spec = params.firstOrNull { it.key == key }
        AppliedChange(key, spec?.label?.ifEmpty { null } ?: key, shownValue(spec, before[key]), shownValue(spec, after[key]))
    }
}

/** What "Copy diagnostic" puts on the clipboard: the plan's command and the planner's whole account. */
fun diagnosticText(args: List<String>, explain: String): String {
    val cmd = if (args.isNotEmpty()) "bmoe-cli " + args.joinToString(" ") else "(no arguments: the plan declines streaming)"
    return if (explain.isNotBlank()) "$cmd\n\n${explain.trim()}\n" else "$cmd\n"
}

/**
 * The model file the Plan screen is for, by its base name: the plan's own (`model`, the path it
 * measured for) while a plan is shown, else what a load would open (the first read-only row with a
 * value, the one Models sets), else the loaded model; "" with none. A plan is for one model, so the
 * screen says which before anyone taps Measure. Same rule as the web UI.
 */
fun planModelName(plan: PlanResult?, params: List<ParamSpec>?, cfg: ConfigState?, loadedPath: String?): String {
    val planned = plan?.takeIf { it.available && !it.none && it.error.isEmpty() }?.model.orEmpty()
    val target = cfg?.let { c ->
        params.orEmpty().filter { it.groupReadOnly }.map { paramValueText(c.value(it.key)) }.firstOrNull { it.isNotEmpty() }
    }.orEmpty()
    val path = planned.ifEmpty { target }.ifEmpty { loadedPath.orEmpty() }
    return path.substringAfterLast('/').substringAfterLast('\\')
}


/** Stable planner reason code to the localized explanation shown beside a device. */
fun planDeviceWhyKey(whyCode: String): String = when (whyCode) {
    "host" -> "plan.device.why.host"
    "whole_model" -> "plan.device.why.wholeModel"
    "unusable_probe" -> "plan.device.why.unusableProbe"
    "unusable_reason" -> "plan.device.why.unusableReason"
    "prompt_same_results" -> "plan.device.why.promptSameResults"
    "layers_and_prompt" -> "plan.device.why.layersAndPrompt"
    "layers" -> "plan.device.why.layers"
    "refused" -> "plan.device.why.refused"
    "not_measured" -> "plan.device.why.notMeasured"
    "prompt_follows_layers" -> "plan.device.why.promptFollowsLayers"
    "armed_for_prompt" -> "plan.device.why.armedForPrompt"
    "device_probe_failed" -> "plan.device.why.probeFailed"
    "device_results_mismatch" -> "plan.device.why.resultsMismatch"
    "device_results_unverified" -> "plan.device.why.resultsUnverified"
    "device_format_unsupported" -> "plan.device.why.formatUnsupported"
    "device_cache_unsupported" -> "plan.device.why.cacheUnsupported"
    "device_layout_incompatible" -> "plan.device.why.layoutIncompatible"
    "device_speed_unmeasured" -> "plan.device.why.speedUnmeasured"
    "device_memory_limited" -> "plan.device.why.memoryLimited"
    "device_model_load_failed" -> "plan.device.why.modelLoadFailed"
    "device_operator_setting" -> "plan.device.why.operatorSetting"
    "device_cache_memory_limited" -> "plan.device.why.cacheMemoryLimited"
    "device_cache_too_small" -> "plan.device.why.cacheTooSmall"
    "device_cache_load_failed" -> "plan.device.why.cacheLoadFailed"
    "device_cache_not_faster" -> "plan.device.why.cacheNotFaster"
    "device_cache_host_preferred" -> "plan.device.why.cacheHostPreferred"
    "device_cache_existing_plan_preferred" -> "plan.device.why.cacheExistingPlanPreferred"
    "prefill_memory_limited" -> "plan.device.why.prefillMemoryLimited"
    "prefill_cache_priority" -> "plan.device.why.prefillCachePriority"
    "prefill_memory_tradeoff" -> "plan.device.why.prefillMemoryTradeoff"
    "prefill_cache_conflict" -> "plan.device.why.prefillCacheConflict"
    "prefill_disabled_by_setting" -> "plan.device.why.prefillDisabledBySetting"
    else -> "plan.device.why.unknown"
}


/** Localized explanatory keys for the planner's actual work phases. Unknown codes are omitted. */
fun planDeviceUseHintKeys(uses: List<String>): List<String> = uses.distinct().mapNotNull { use ->
    when (use) {
        "layers" -> "plan.device.use.detail.layers"
        "prompt" -> "plan.device.use.detail.prompt"
        "tokens" -> "plan.device.use.detail.tokens"
        else -> null
    }
}


/** Memory pool explanations distinguish process RAM accounting from accelerator pool budgets. */
fun planMemoryPoolHintKey(poolName: String): String =
    if (poolName == "host") "plan.android.memoryHint.host"
    else "plan.android.memoryHint.device"


/** Explicit device state supplied by the native planner; unknown codes remain unknown. */
fun planDeviceStateKey(stateCode: String): String = when (stateCode) {
    "cpu_selected" -> "plan.device.state.cpuSelected"
    "cpu_reference" -> "plan.device.state.cpuReference"
    "selected" -> "plan.device.state.selected"
    "detected" -> "plan.device.state.detected"
    "probe_failed" -> "plan.device.state.probeFailed"
    "results_mismatch" -> "plan.device.state.resultsMismatch"
    else -> "plan.device.state.unknown"
}


/** The planner's device kind is a closed protocol field; unknown values stay explicitly unknown. */
fun planDeviceKindKey(kind: String): String = when (kind) {
    "cpu" -> "plan.device.kind.cpu"
    "card" -> "plan.device.kind.card"
    "shared" -> "plan.device.kind.shared"
    else -> "plan.device.kind.unknown"
}
