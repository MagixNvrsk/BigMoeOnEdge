package io.bigmoeonedge.app.ui

import androidx.compose.foundation.layout.*
import androidx.compose.material.icons.Icons
import androidx.compose.material.icons.filled.Close
import androidx.compose.material3.*
import androidx.compose.runtime.*
import androidx.compose.ui.Alignment
import androidx.compose.ui.Modifier
import androidx.compose.ui.platform.LocalContext
import androidx.compose.ui.text.style.TextOverflow
import androidx.compose.ui.unit.dp
import androidx.compose.ui.unit.sp
import androidx.lifecycle.compose.collectAsStateWithLifecycle
import io.bigmoeonedge.app.chat.Chat
import io.bigmoeonedge.app.text.Words
import io.bigmoeonedge.app.data.AppPrefs
import io.bigmoeonedge.app.data.formatBytes
import io.bigmoeonedge.app.data.ModelDownloader
import io.bigmoeonedge.app.data.downloadSummary
import io.bigmoeonedge.app.data.runningTransfers
import io.bigmoeonedge.app.engine.Engine
import io.bigmoeonedge.app.engine.EngineUi
import io.bigmoeonedge.app.engine.contextWarning
import io.bigmoeonedge.app.engine.openAppSettings
import io.bigmoeonedge.app.engine.text
import kotlinx.coroutines.flow.filterIsInstance
import kotlinx.coroutines.launch

/**
 * The status line over every screen (docs/screens.md, "The status line"): what the engine asks a
 * person to know, with the way out when there is one (Models when it has nothing, the app's settings when the
 * system denies it the network), the app's running downloads leading to Models, and, for a loaded
 * model whose context is below what a client of the server sends, while it serves the network, a
 * second line saying so with the setting that raises it (all of it the server's: `model.ctx_advice`),
 * until it is dismissed for that model and context. A model ready shows nothing, and so does one
 * writing an answer the screen shows: it is not a strip over the screen (the web UI's notices, one
 * rule on every UI). An answer the screen does not show (a network client's, or the open
 * conversation's while another screen is up) is said with Stop, the only way to end it from there.
 * A measurement or a load under way has Stop too ([Engine.stopLoad]), and what Stop ended is said
 * here, not as an error, until it is dismissed or the next one starts.
 * `onChat`: the chat screen is the one up, where the composer has the open conversation's Stop.
 */
@Composable
fun EngineStatusLine(onChat: Boolean, onOpenModels: () -> Unit, onOpenSetting: (String) -> Unit) {
    val engine by Engine.state.collectAsStateWithLifecycle()
    val chat by Chat.state.collectAsStateWithLifecycle()
    val context = LocalContext.current
    val scope = rememberCoroutineScope()
    val info = engine.info
    var live by remember { mutableStateOf<Map<String, ModelDownloader.Progress>>(emptyMap()) }
    LaunchedEffect(Unit) {
        ModelDownloader.events(context).filterIsInstance<ModelDownloader.Event.InFlight>().collect { live = it.downloads }
    }
    val catalog = engine.models?.catalog.orEmpty()
    val downloads = remember(live, catalog) { downloadSummary(runningTransfers(catalog, live) { ModelDownloader.entryProgress(context, it, live) }) }

    val toSettings = Words.t("network.allow") to { openAppSettings(context) }
    val toModels = Words.t("plan.chooseModel") to onOpenModels
    val stop = (if (engine.stopping) Words.t("status.stopping") else Words.t("status.stop")) to { if (!engine.stopping) Engine.stopLoad() }
    // A measurement asked for on Machine, with a model loaded or not: it loads nothing after.
    val statusKind = engine.statusKind(onChat, chat.running || chat.sending)
    val (text, action) = when (statusKind) {
        io.bigmoeonedge.app.engine.EngineStatusKind.NETWORK_DENIED -> engine.serverError.orEmpty() to toSettings
        io.bigmoeonedge.app.engine.EngineStatusKind.UNREACHABLE ->
            (engine.serverError?.lineSequence()?.firstOrNull()?.take(120) ?: Words.t("buddy.unreachable")) to null
        io.bigmoeonedge.app.engine.EngineStatusKind.WAKING -> Words.t("buddy.waking") to null
        io.bigmoeonedge.app.engine.EngineStatusKind.MEASURING -> Words.t("status.measuring.long") to stop
        io.bigmoeonedge.app.engine.EngineStatusKind.PLANNING -> Words.t("buddy.measuring") to stop
        io.bigmoeonedge.app.engine.EngineStatusKind.LOADING -> Words.t("buddy.loading") to stop
        io.bigmoeonedge.app.engine.EngineStatusKind.ERROR ->
            "${Words.t("status.error")}: ${info?.error.orEmpty().take(120)}" to toModels.copy(first = Words.t("nav.models"))
        io.bigmoeonedge.app.engine.EngineStatusKind.STOPPED_MEASURE ->
            Words.t("status.stopped.measure") to (Words.t("action.dismiss") to { Engine.dismissStopped() })
        io.bigmoeonedge.app.engine.EngineStatusKind.STOPPED_LOAD ->
            Words.t("status.stopped.load") to (Words.t("action.dismiss") to { Engine.dismissStopped() })
        io.bigmoeonedge.app.engine.EngineStatusKind.NO_MODEL -> Words.t("buddy.noModel") to toModels
        io.bigmoeonedge.app.engine.EngineStatusKind.GENERATING ->
            Words.t("status.generating") to (Words.t("status.stop") to { scope.launch { Engine.cancel() }; Unit })
        io.bigmoeonedge.app.engine.EngineStatusKind.HIDDEN -> null to null
    }
    if (text != null || downloads != null) Surface(color = MaterialTheme.colorScheme.surfaceVariant, modifier = Modifier.fillMaxWidth()) {
        Row(Modifier.padding(horizontal = 16.dp, vertical = 2.dp), verticalAlignment = Alignment.CenterVertically) {
            // The denial is the one status a person must read whole to act on: it may wrap.
            Text(text.orEmpty(), fontSize = 12.sp, maxLines = if (engine.networkDenied || engine.stopped.isNotEmpty()) 3 else 1, overflow = TextOverflow.Ellipsis, modifier = Modifier.weight(1f))
            if (downloads != null) {
                TextButton(shape = Corner, onClick = onOpenModels, contentPadding = PaddingValues(horizontal = 8.dp)) { Text(downloads.text, fontSize = 12.sp) }
            }
            if (action != null) TextButton(shape = Corner, onClick = action.second, contentPadding = PaddingValues(horizontal = 8.dp)) { Text(action.first, fontSize = 12.sp) }
        }
    }
    val ctx = contextWarning(info?.model.takeIf { engine.serverUp && info?.ready == true }, engine.params)
    var dismissed by remember { mutableStateOf(AppPrefs.ctxWarningDismissed(context)) }
    val draftMemory = info?.takeIf { it.ready }?.draftMemory?.takeIf { it.available }
    var showDraftMemory by remember { mutableStateOf(false) }
    LaunchedEffect(draftMemory) { showDraftMemory = false }
    if (draftMemory != null) {
        Card(Modifier.fillMaxWidth()) {
            Column(Modifier.padding(horizontal = 16.dp, vertical = 8.dp)) {
                Row(verticalAlignment = Alignment.CenterVertically) {
                    Text(Words.t("draft.memory.title"), style = MaterialTheme.typography.titleSmall, modifier = Modifier.weight(1f))
                    TextButton(onClick = { showDraftMemory = !showDraftMemory }, contentPadding = PaddingValues(horizontal = 8.dp)) {
                        Text(Words.t(if (showDraftMemory) "action.hideDetails" else "action.showDetails"))
                    }
                }
                if (showDraftMemory) {
                    Column(verticalArrangement = Arrangement.spacedBy(8.dp)) {
                        Text(Words.t("draft.memory.actual"), style = MaterialTheme.typography.bodySmall,
                            color = MaterialTheme.colorScheme.onSurfaceVariant)
                        draftMemory.modelSourceBytes?.let { bytes ->
                            Text(Words.t("draft.memory.modelSource", "size" to formatBytes(bytes)), style = MaterialTheme.typography.bodySmall)
                        }
                        draftMemory.modelTotalBytes?.let { bytes ->
                            Text(Words.t("draft.memory.modelTotal", "size" to formatBytes(bytes)), style = MaterialTheme.typography.bodySmall)
                        }
                        draftMemory.modelUnclassifiedBytes?.let { bytes ->
                            val needsReview = bytes > 0L
                            Text(
                                Words.t(
                                    if (needsReview) "draft.memory.modelUnclassified.warning" else "draft.memory.modelUnclassified",
                                    "size" to formatBytes(bytes),
                                ),
                                style = MaterialTheme.typography.bodySmall,
                                color = if (needsReview) MaterialTheme.colorScheme.tertiary else MaterialTheme.colorScheme.onSurfaceVariant,
                            )
                        }
                        draftMemory.modelBytesConsistent?.let { consistent ->
                            Text(Words.t("draft.memory.modelConsistent.$consistent"), style = MaterialTheme.typography.bodySmall,
                                color = if (consistent) MaterialTheme.colorScheme.onSurfaceVariant else MaterialTheme.colorScheme.error)
                        }
                        Text(Words.t("draft.memory.source", "source" to Words.t("draft.memory.source.${draftMemory.schedulerComputeSource}")),
                            style = MaterialTheme.typography.bodySmall, color = MaterialTheme.colorScheme.onSurfaceVariant)
                        Text(Words.t("draft.memory.reallocations",
                            "same" to (draftMemory.schedulerReallocationsSameSize?.toString() ?: "—"),
                            "changed" to (draftMemory.schedulerReallocationsChangedSize?.toString() ?: "—")),
                            style = MaterialTheme.typography.bodySmall)
                        draftMemory.devices.forEach { device ->
                            Column(verticalArrangement = Arrangement.spacedBy(2.dp)) {
                                Text(device.device, style = MaterialTheme.typography.labelLarge)
                                Text(
                                    Words.t(
                                        if (device.modelAvailable) "draft.memory.modelDevice" else "draft.memory.modelDeviceUnavailable",
                                        "size" to formatBytes(device.modelBytes),
                                    ),
                                    style = MaterialTheme.typography.bodySmall,
                                )
                                Text(Words.t(if (device.kvStateAvailable) "draft.memory.kv" else "draft.memory.kvUnavailable",
                                    "size" to formatBytes(device.kvStateBytes)), style = MaterialTheme.typography.bodySmall)
                                val computeKey = when {
                                    !device.schedulerComputeAvailable -> "draft.memory.computeUnavailable"
                                    draftMemory.schedulerComputeSource == "expected_no_alloc" -> "draft.memory.computeExpected"
                                    else -> "draft.memory.compute"
                                }
                                Text(Words.t(computeKey, "size" to formatBytes(device.computeBytes)), style = MaterialTheme.typography.bodySmall)
                                if (device.schedulerComputeAvailable) {
                                    Text(Words.t("draft.memory.schedulerHistory",
                                        "peak" to formatBytes(device.schedulerComputePeakBytes),
                                        "changes" to device.schedulerCapacityChanges.toString()), style = MaterialTheme.typography.bodySmall)
                                }
                                val inputText = if (device.inputAvailable && device.inputKind != "unavailable") {
                                    // words-family: draft.memory.inputKind.
                                    Words.t("draft.memory.input", "size" to formatBytes(device.inputBytes),
                                        "kind" to Words.t("draft.memory.inputKind.${device.inputKind}"))
                                } else Words.t("draft.memory.inputUnavailable")
                                Text(inputText, style = MaterialTheme.typography.bodySmall)
                            }
                        }
                    }
                }
            }
        }
    }
    if (ctx?.warn == true && ctx.dismissKey != dismissed) {
        Surface(color = tokens.warnTint, modifier = Modifier.fillMaxWidth()) {
            Row(Modifier.padding(horizontal = 16.dp, vertical = 2.dp), verticalAlignment = Alignment.CenterVertically) {
                Text(ctx.text(), fontSize = 12.sp, maxLines = 3, overflow = TextOverflow.Ellipsis, modifier = Modifier.weight(1f))
                TextButton(shape = Corner, onClick = { onOpenSetting(ctx.key) }, contentPadding = PaddingValues(horizontal = 8.dp)) {
                    Text(Words.t("context.raise", "label" to ctx.label), fontSize = 12.sp)
                }
                IconButton(onClick = {
                    AppPrefs.setCtxWarningDismissed(context, ctx.dismissKey)
                    dismissed = ctx.dismissKey
                }) { Icon(Icons.Filled.Close, contentDescription = Words.t("context.dismiss")) }
            }
        }
    }
}
