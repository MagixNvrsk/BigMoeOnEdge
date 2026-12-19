package io.bigmoeonedge.app.ui

import androidx.compose.foundation.ExperimentalFoundationApi
import androidx.compose.foundation.background
import androidx.compose.foundation.border
import androidx.compose.foundation.clickable
import androidx.compose.foundation.layout.*
import androidx.compose.foundation.relocation.BringIntoViewRequester
import androidx.compose.foundation.relocation.bringIntoViewRequester
import androidx.compose.foundation.rememberScrollState
import androidx.compose.foundation.selection.selectable
import androidx.compose.foundation.selection.selectableGroup
import androidx.compose.foundation.verticalScroll
import androidx.compose.material.icons.Icons
import androidx.compose.material.icons.filled.Check
import androidx.compose.material3.*
import androidx.compose.runtime.*
import androidx.compose.ui.Alignment
import androidx.compose.ui.Modifier
import androidx.compose.ui.focus.FocusRequester
import androidx.compose.ui.focus.focusRequester
import androidx.compose.ui.focus.onFocusChanged
import androidx.compose.ui.platform.LocalClipboardManager
import androidx.compose.ui.platform.LocalContext
import androidx.compose.ui.semantics.Role
import androidx.compose.ui.text.AnnotatedString
import androidx.compose.ui.text.font.FontFamily
import androidx.compose.ui.text.font.FontWeight
import androidx.compose.ui.text.input.ImeAction
import androidx.compose.ui.text.input.KeyboardType
import androidx.compose.foundation.text.KeyboardActions
import androidx.compose.foundation.text.KeyboardOptions
import androidx.compose.ui.unit.dp
import androidx.compose.ui.unit.sp
import androidx.lifecycle.compose.collectAsStateWithLifecycle
import io.bigmoeonedge.app.text.Words
import io.bigmoeonedge.app.data.AppPrefs
import io.bigmoeonedge.app.data.EngineLog
import io.bigmoeonedge.app.engine.ConfigState
import io.bigmoeonedge.app.engine.ContextWarning
import io.bigmoeonedge.app.engine.contextWarning
import io.bigmoeonedge.app.engine.text
import io.bigmoeonedge.app.engine.Engine
import io.bigmoeonedge.app.engine.ParamSpec
import io.bigmoeonedge.app.engine.UpdateInfo
import io.bigmoeonedge.app.engine.LanAddress
import io.bigmoeonedge.app.engine.ListenPort
import io.bigmoeonedge.app.engine.resettableKeys
import io.bigmoeonedge.app.engine.advancedCards
import io.bigmoeonedge.app.engine.settingsCards
import io.bigmoeonedge.app.engine.yoursIn
import io.bigmoeonedge.app.engine.onMachine
import kotlinx.coroutines.delay
import kotlinx.coroutines.launch

/** The open state's keys for the app's own sections: never a group of the table, whose keys are the engine's. */
private const val APP_SECTION = " app"
private const val SHARE_SECTION = " share"
private const val LOOK_SECTION = " appearance"
private const val ADVANCED_SECTION = " advanced"
private const val YOURS_SECTION = " yours"
private fun advancedCard(group: String) = " advanced:$group"

/**
 * Settings, rendered from the engine's parameter table (`GET /api/params`) and nothing else: one
 * card per group in the table's order listing the rows the table offers a form (docs/screens.md,
 * "Settings"). The groups, rows, types, bounds and help all come from the
 * engine, so a knob added there appears here with no app change. Values live in the server's
 * layers; a value set here is the person's and a plan never overrides it. [target] is a parameter a
 * link points at (the Plan screen, the context warning): the page lands on that row and calls
 * [onLanded]. The few settings that are this app's own close the page, and with the metrics switch
 * on, [onOpenMetrics] is one tap from here.
 */
@OptIn(ExperimentalMaterial3Api::class)
@Composable
fun SettingsScreen(
    modifier: Modifier = Modifier,
    target: String = "",
    onLanded: () -> Unit = {},
    onOpenMetrics: () -> Unit = {},
    onOpenMachine: () -> Unit = {},
) {
    val context = LocalContext.current
    val engine by Engine.state.collectAsStateWithLifecycle()
    val scope = rememberCoroutineScope()
    val snackbar = remember { SnackbarHostState() }
    // Open state per card, by group: every card starts folded, so the page opens as a short list of
    // what can be set and a person opens the one they came for.
    var openCards by remember { mutableStateOf(mapOf<String, Boolean>()) }
    var yoursListed by remember { mutableStateOf(emptyList<String>()) }
    var landedOn by remember { mutableStateOf("") }
    // A link from inside this screen (the context line under "Serve on the network") lands the same way.
    var jump by remember { mutableStateOf("") }
    val landing = target.ifEmpty { jump }
    var confirmReset by remember { mutableStateOf(false) }

    fun set(key: String, value: Any?) = scope.launch {
        ConfigSaves.save(mapOf(key to value)).onFailure { snackbar.showSnackbar(failed(Words.t("settings.saveFailed"), it)) }
    }
    fun reset(keys: List<String>) = scope.launch {
        ConfigSaves.save(emptyMap(), keys).onFailure { snackbar.showSnackbar(failed(Words.t("settings.saveFailed"), it)) }
    }

    val params = engine.params
    val cfg = engine.config
    // A path is set at launch, not over the API: only a read-only group's (chosen on Models) is shown.
    val settable = remember(params) { params?.filter { it.type != "path" || it.groupReadOnly } }

    // A link to one setting lands on it: its group's card opened (under Advanced settings for
    // a row the form leaves out); the row itself scrolls into view. Once per link, so editing another field afterwards does not jump back.
    LaunchedEffect(landing, settable, cfg != null) {
        if (landing.isEmpty() || settable == null || cfg == null) return@LaunchedEffect
        val spec = settable.firstOrNull { it.key == landing }
        onLanded()
        jump = ""
        if (spec == null) return@LaunchedEffect
        openCards = openCards + when {
            advancedCards(settable).any { c -> spec in c.params } -> mapOf(ADVANCED_SECTION to true, advancedCard(spec.group) to true)
            else -> mapOf(spec.group to true)
        }
        landedOn = spec.key
    }

    Scaffold(
        modifier = modifier,
        topBar = { TopAppBar(title = { Text(Words.t("nav.settings")) }, actions = { SavingNote(Modifier.padding(end = 16.dp)) }, navigationIcon = { Box(Modifier.padding(start = 16.dp)) { BrandMark(wordmark = false) } }, colors = shellTopBarColors()) },
        snackbarHost = { SnackbarHost(snackbar) },
    ) { padding ->
        Column(
            Modifier.padding(padding).fillMaxSize().verticalScroll(rememberScrollState()).padding(16.dp),
            verticalArrangement = Arrangement.spacedBy(14.dp),
        ) {
            // First, because it is the one setting that reaches past this phone; its header says the state
            // with the card folded.
            val ctx = contextWarning(engine.info?.model.takeIf { engine.serverUp && engine.info?.ready == true }, params)
            ShareSection(openCards[SHARE_SECTION] == true, { openCards = openCards + (SHARE_SECTION to it) }, engine.port, ctx) { jump = it }
            val lookOpen = openCards[LOOK_SECTION] == true
            FoldCard(Words.t("settings.appearance"), lookOpen, onToggle = { openCards = openCards + (LOOK_SECTION to !lookOpen) }) {
                Appearance()
            }
            if (cfg != null && engine.ready && (cfg.reloadRequired || cfg.reloadKeys.isNotEmpty())) {
                ElevatedCard(Modifier.fillMaxWidth()) {
                    Row(Modifier.padding(12.dp), verticalAlignment = Alignment.CenterVertically) {
                        Text(Words.t("settings.reloadNeeded"), fontSize = 13.sp, modifier = Modifier.weight(1f))
                        TextButton(
                            shape = Corner, enabled = cfg.valid,
                            onClick = { scope.launch { Engine.load(null).onFailure { snackbar.showSnackbar(failed(Words.t("settings.reloadFailed"), it)) } } },
                        ) { Text(Words.t("settings.reload")) }
                    }
                }
            }
            if (cfg != null && !cfg.valid) {
                Text(Words.t("settings.configInvalid", "error" to cfg.error), color = MaterialTheme.colorScheme.error, fontSize = 13.sp)
            }

            // While the engine restarts (a sharing change, a new key) the rows stay where they are, so the
            // page keeps its length and its scroll; a line above says why a change waits.
            if (!engine.serverUp) {
                Text(
                    if (params != null) Words.t("engine.restarting") else Words.t("engine.notRunning"),
                    color = if (params != null) MaterialTheme.colorScheme.onSurfaceVariant else MaterialTheme.colorScheme.error,
                    fontSize = 13.sp,
                )
            }
            when {
                settable == null || cfg == null -> if (engine.serverUp) Text(Words.t("engine.waiting"), fontSize = 13.sp, color = MaterialTheme.colorScheme.onSurfaceVariant)
                else -> {
                    val decisions = remember(cfg.plan) { cfg.plan.orEmpty().associateBy { it.knob } }
                    val cards = remember(settable) { settingsCards(settable) }
                    // Every other row, behind one fold and cut into the same groups.
                    val advanced = remember(settable) { advancedCards(settable) }
                    val resettable = remember(settable, cfg) { resettableKeys(cfg.userKeys, cfg.launchKeys, settable) }

                    @Composable
                    fun rows(specs: List<ParamSpec>, readOnly: Boolean = false, landing: String = "", showLevel: Boolean = false) = specs.forEach { spec ->
                        key(spec.key) {
                            ParamRow(
                                spec, cfg, decisions[spec.key], readOnly = readOnly, landing = spec.key == landing,
                                onSet = { set(spec.key, it) }, onReset = { reset(listOf(spec.key)) }, showLevel = showLevel,
                            )
                        }
                    }

                    // Every value the person set, in one list. The list is taken as the card opens: a row
                    // set or reset while it is open stays where it is, so nothing moves under the finger,
                    // and one just reset can be set again.
                    val mine = remember(settable, cfg) { yoursIn(settable, cfg.userKeys) }
                    val yoursOpen = openCards[YOURS_SECTION] == true
                    val listed = if (yoursOpen) settable.filter { it.key in yoursListed } else mine
                    if (listed.isNotEmpty()) {
                        FoldCard(
                            "${Words.t("settings.yours")}, ${listed.size}", yoursOpen,
                            onToggle = { yoursListed = mine.map { it.key }; openCards = openCards + (YOURS_SECTION to !yoursOpen) },
                        ) {
                            rows(listed, showLevel = true)
                            if (resettable.isNotEmpty()) {
                                TextButton(shape = Corner, onClick = { confirmReset = true }, contentPadding = PaddingValues(horizontal = 0.dp)) {
                                    Text("${Words.t("settings.reset.all")} (${resettable.size})", fontSize = 13.sp)
                                }
                            }
                        }
                    }
                    if (confirmReset) {
                        AlertDialog(
                            onDismissRequest = { confirmReset = false },
                            title = { Text(Words.t("settings.reset.confirmTitle")) },
                            text = {
                                Text(
                                    Words.t("settings.reset.description.${if (resettable.size == 1) "one" else "other"}", "n" to resettable.size),
                                    fontSize = 13.sp,
                                )
                            },
                            confirmButton = { TextButton(shape = Corner, onClick = { confirmReset = false; reset(resettable) }) { Text(Words.t("action.reset")) } },
                            dismissButton = { TextButton(shape = Corner, onClick = { confirmReset = false }) { Text(Words.t("action.keep")) } },
                        )
                    }

                    cards.forEach { c ->
                        val open = openCards[c.group] == true
                        FoldCard(c.label, open, onToggle = { openCards = openCards + (c.group to !open) }, status = yoursNote(c.params, cfg)) {
                            rows(c.params, readOnly = c.readOnly, landing = landedOn)
                        }
                    }
                    // The Wizard walks through how this machine runs the model, beside the plan that chooses it.
                    if (settable.any { it.onMachine() }) {
                        BmoeCard(Modifier.clickable(onClick = onOpenMachine), padding = 12.dp) {
                            Row(verticalAlignment = Alignment.CenterVertically) {
                                Text(Words.t("settings.onMachine"), fontWeight = FontWeight.Bold, fontSize = 15.sp, modifier = Modifier.weight(1f))
                                Text(Words.t("settings.onMachine.open") + " >", fontSize = 13.sp, color = MaterialTheme.colorScheme.primary)
                            }
                        }
                    }
                    if (advanced.isNotEmpty()) {
                        val advOpen = openCards[ADVANCED_SECTION] == true
                        FoldCard(
                            "${Words.t("settings.advanced")}, ${advanced.sumOf { it.params.size }}",
                            advOpen, onToggle = { openCards = openCards + (ADVANCED_SECTION to !advOpen) },
                            status = yoursNote(advanced.flatMap { it.params }, cfg),
                        ) {
                            advanced.forEach { c ->
                                val key = advancedCard(c.group)
                                val open = openCards[key] == true
                                FoldCard(c.label, open, onToggle = { openCards = openCards + (key to !open) }, status = yoursNote(c.params, cfg)) {
                                    rows(c.params, landing = landedOn, showLevel = true)
                                }
                            }
                        }
                    }
                }
            }

            HorizontalDivider(color = tokens.line)
            val appOpen = openCards[APP_SECTION] == true
            FoldCard(Words.t("settings.thisApp"), appOpen, onToggle = { openCards = openCards + (APP_SECTION to !appOpen) }) {
                AppSettings(engine.serverUp)
            }
            // Always here, on every front-end: a switch elsewhere hid it, and the person could not find it (#465).
            BmoeCard(Modifier.clickable(onClick = onOpenMetrics), padding = 12.dp) {
                Row(verticalAlignment = Alignment.CenterVertically) {
                    Text(Words.t("settings.section.metrics"), fontWeight = FontWeight.Bold, fontSize = 15.sp, color = MaterialTheme.colorScheme.primary, modifier = Modifier.weight(1f))
                    Text(">", color = MaterialTheme.colorScheme.onSurfaceVariant)
                }
                Hint(Words.t("settings.metrics.help"))
            }
            if (io.bigmoeonedge.app.BuildConfig.RELEASE_UPDATES) Updates(engine.serverUp)
            engine.info?.let { Text(Words.t("engine.version", "version" to it.version), fontSize = 11.sp, color = MaterialTheme.colorScheme.onSurfaceVariant) }
            Spacer(Modifier.height(24.dp))
        }
    }
}

/** "2 set by you" beside a card's title, nothing where the person set none of its [rows]. */
private fun yoursNote(rows: List<ParamSpec>, cfg: ConfigState): (@Composable () -> Unit)? {
    val n = yoursIn(rows, cfg.userKeys).size
    return if (n == 0) null else ({ Text(Words.t("machine.step.yours", "n" to n), fontSize = 12.sp, color = MaterialTheme.colorScheme.primary) })
}

/** A box that folds: its title, a [status] beside it and its help line always, its content once opened. */
@Composable
private fun FoldCard(
    title: String,
    open: Boolean,
    onToggle: () -> Unit,
    status: (@Composable () -> Unit)? = null,
    /** A line under the title, folded or not: only what the person must know before opening the card. */
    note: String = "",
    content: @Composable ColumnScope.() -> Unit,
) {
    BmoeCard(padding = 12.dp) {
        Column(Modifier.fillMaxWidth().clickable(onClick = onToggle)) {
            Row(verticalAlignment = Alignment.CenterVertically) {
                Text(title, fontWeight = FontWeight.Bold, fontSize = 15.sp, color = MaterialTheme.colorScheme.primary, modifier = Modifier.weight(1f))
                status?.let { Spacer(Modifier.width(8.dp)); it() }
                Spacer(Modifier.width(8.dp))
                Text(if (open) "v" else ">", color = MaterialTheme.colorScheme.onSurfaceVariant)
            }
            if (note.isNotEmpty()) Hint(note)
        }
        if (open) content()
    }
}

/**
 * Serve on the network: the switch, and once on, what a client on another device needs (the
 * address with the port the server took, the key, the context a client asks for), the port the
 * person prefers, and what sharing costs (the traffic is in clear). The header says the state with
 * the card folded, so whether the phone is reachable is never hidden.
 */
@Composable
private fun ShareSection(open: Boolean, onOpen: (Boolean) -> Unit, port: Int?, ctx: ContextWarning?, onRaise: (String) -> Unit) {
    val context = LocalContext.current
    val clipboard = LocalClipboardManager.current
    var share by remember { mutableStateOf(AppPrefs.shareOnNetwork(context)) }
    var key by remember { mutableStateOf(AppPrefs.apiKey(context)) }
    var showKey by remember { mutableStateOf(false) }
    // The phone's own address on this network, followed as the network changes (only while shared):
    // what a client types, not a placeholder to work out.
    var lan by remember { mutableStateOf(emptyList<String>()) }
    if (share) {
        DisposableEffect(Unit) {
            lan = LanAddress.current(context)
            onDispose(LanAddress.watch(context) { lan = it })
        }
    }
    val first = lan.firstOrNull()
    // Said while folded too: that this phone is a server other devices and apps may use is the
    // card's point, not a detail behind it.
    FoldCard(
        Words.t("network.title"), open, onToggle = { onOpen(!open) }, note = Words.t("network.help"),
        status = {
            val (text, colour) = when {
                !share -> Words.t("network.off") to MaterialTheme.colorScheme.onSurfaceVariant
                first == null -> Words.t("network.noNetwork") to warnColor()
                port == null -> Words.t("status.connecting") to MaterialTheme.colorScheme.onSurfaceVariant
                else -> Words.t("network.on", "address" to LanAddress.address(first, port)) to MaterialTheme.colorScheme.onSurfaceVariant
            }
            Text(text, fontSize = 12.sp, color = colour, maxLines = 1)
        },
    ) {
        SwitchRow(
            Words.t("network.title"),
            Words.t("network.description"),
            share,
        ) { on ->
            share = on
            AppPrefs.setShareOnNetwork(context, on)
            Engine.restart(context)
        }
        if (!share) return@FoldCard
        Text(Words.t("network.address"), fontSize = 12.sp, color = MaterialTheme.colorScheme.onSurfaceVariant)
        if (lan.isEmpty()) {
            Text(
                Words.t("network.noConnection"),
                fontSize = 12.sp, color = warnColor(),
            )
        }
        if (port == null && lan.isNotEmpty()) Hint(Words.t("network.starting"))
        if (port != null) lan.forEach { ip ->
            val address = LanAddress.address(ip, port)
            Row(verticalAlignment = Alignment.CenterVertically, horizontalArrangement = Arrangement.spacedBy(8.dp)) {
                Text(address, fontFamily = MonoFont, fontSize = 15.sp, modifier = Modifier.weight(1f))
                TextButton(shape = Corner, onClick = { clipboard.setText(AnnotatedString(address)) }) { Text(Words.t("action.copy")) }
            }
        }
        Text(Words.t("network.apiKey"), fontSize = 12.sp, color = MaterialTheme.colorScheme.onSurfaceVariant)
        // Masked: the screen may be seen or recorded, and the key is what lets a device in. On its
        // own full-width line, wrapping if it must: a key cut short is copied by hand short and
        // answered 401. Shown in blocks of four to read it off; the text is not selectable, and Copy
        // copies the raw key.
        Text(
            (if (showKey) key else "•".repeat(key.length)).chunked(4).joinToString(" "),
            fontFamily = MonoFont, fontSize = 15.sp, modifier = Modifier.fillMaxWidth(),
        )
        Row(verticalAlignment = Alignment.CenterVertically, horizontalArrangement = Arrangement.spacedBy(4.dp)) {
            TextButton(shape = Corner, onClick = { showKey = !showKey }) { Text(Words.t(if (showKey) "action.hideValue" else "action.showValue")) }
            TextButton(shape = Corner, onClick = { clipboard.setText(AnnotatedString(key)) }) { Text(Words.t("action.copy")) }
            TextButton(shape = Corner, onClick = { key = AppPrefs.regenerateApiKey(context); Engine.restart(context) }) { Text(Words.t("network.newKey")) }
        }
        if (first != null && port != null) Hint(Words.t("network.clientHint", "url" to LanAddress.url(first, port)))
        PortField(port)
        // Where the clients are switched on, what they need: said here whether or not the status
        // line's warning was dismissed.
        if (ctx?.short == true) {
            Row(verticalAlignment = Alignment.CenterVertically) {
                Text(ctx.text(), fontSize = 12.sp, color = warnColor(), modifier = Modifier.weight(1f))
                TextButton(shape = Corner, onClick = { onRaise(ctx.key) }) { Text(Words.t("network.raise", "label" to ctx.label)) }
            }
        }
        Text(Words.t("network.warning"), fontSize = 12.sp, color = warnColor())
    }
}

/**
 * The port the person prefers for the server, empty for the server's own default. Applied by
 * restarting the engine; the server moves past a port another program holds, and the field then says
 * where it went, so a client set up for the chosen port is pointed at the one in use.
 */
@Composable
private fun PortField(listening: Int?) {
    val context = LocalContext.current
    var chosen by remember { mutableStateOf(AppPrefs.port(context)) }
    var text by remember { mutableStateOf(if (chosen > 0) chosen.toString() else "") }
    var error by remember { mutableStateOf<String?>(null) }
    fun commit() {
        val p = ListenPort.chosen(text)
        if (p == null) {
            error = Words.t("port.invalid", "min" to ListenPort.MIN, "max" to ListenPort.MAX)
            return
        }
        error = null
        if (p == chosen) return
        chosen = p
        AppPrefs.setPort(context, p)
        Engine.restart(context)
    }
    val hint = error ?: when {
        listening == null -> null
        chosen > 0 && listening != chosen -> Words.t("port.inUse", "chosen" to chosen, "listening" to listening)
        else -> Words.t("port.listening", "listening" to listening)
    }
    OutlinedTextField(
        value = text,
        onValueChange = { text = it; error = null },
        label = { Text(Words.t("port.label")) },
        placeholder = { Text(Words.t("port.default")) },
        isError = error != null,
        supportingText = hint?.let { { Text(it) } },
        singleLine = true,
        keyboardOptions = KeyboardOptions(keyboardType = KeyboardType.Number, imeAction = ImeAction.Done),
        keyboardActions = KeyboardActions(onDone = { commit() }),
        modifier = Modifier.fillMaxWidth().onFocusChanged { if (!it.isFocused) commit() },
    )
}

/**
 * Updates, as on every front-end: nothing checks in the background, the button asks the server to
 * read the signed release feed. A newer release opens its page, where the APK is installed over
 * this one (the release key is the same every time, so models and settings stay).
 */
@Composable
private fun Updates(serverUp: Boolean) {
    val context = LocalContext.current
    val scope = rememberCoroutineScope()
    var info by remember { mutableStateOf<UpdateInfo?>(null) }
    var checking by remember { mutableStateOf(false) }
    var error by remember { mutableStateOf("") }
    BmoeCard(padding = 12.dp) {
        Text(Words.t("updates.title"), fontWeight = FontWeight.Bold, fontSize = 15.sp, color = MaterialTheme.colorScheme.primary)
        val i = info
        Row(verticalAlignment = Alignment.CenterVertically, horizontalArrangement = Arrangement.spacedBy(8.dp)) {
            Column(Modifier.weight(1f)) {
                if (i == null) {
                    Hint(Words.t("updates.none"))
                } else {
                    Text(Words.t("updates.current", "version" to i.current), fontSize = 13.sp)
                    Text(Words.t(if (i.available) "updates.available" else "updates.latest", "version" to i.latest), fontSize = 12.sp, color = MaterialTheme.colorScheme.onSurfaceVariant)
                }
            }
            OutlinedButton(
                shape = Corner,
                enabled = serverUp && !checking,
                onClick = {
                    checking = true
                    error = ""
                    scope.launch {
                        Engine.checkUpdate().onSuccess { info = it }.onFailure { error = it.message?.takeIf(String::isNotBlank) ?: Words.t("updates.noAnswer") }
                        checking = false
                    }
                },
            ) { Text(if (checking) Words.t("updates.checking") else Words.t("updates.check")) }
        }
        val page = i?.releasePage
        if (i != null && i.available && page != null) {
            Button(shape = Corner, colors = primaryButtonColors(), modifier = Modifier.fillMaxWidth(), onClick = {
                runCatching {
                    context.startActivity(android.content.Intent(android.content.Intent.ACTION_VIEW, android.net.Uri.parse(page)))
                }
            }) { Text(Words.t("updates.get", "version" to i.latest)) }
            Hint(Words.t("updates.installHelp"))
        }
        if (error.isNotEmpty()) Text(Words.t("updates.error", "error" to error), fontSize = 12.sp, color = warnColor())
        if (!serverUp) Hint(Words.t("updates.startEngine"))
    }
}

/** How the app looks: the theme (System, or one palette), applied at once. */
@Composable
private fun Appearance() {
    val context = LocalContext.current
    val theme by AppPrefs.theme(context).collectAsStateWithLifecycle()
    Column(Modifier.fillMaxWidth().padding(vertical = 4.dp).selectableGroup(), verticalArrangement = Arrangement.spacedBy(2.dp)) {
        Text(Words.t("settings.language"), fontSize = 15.sp)
        Hint(Words.t("settings.language.help"))
        val languageChoice = AppPrefs.languageChoice(context)
        AppPrefs.LANGUAGES.forEach { value ->
            val label = when (value) {
                AppPrefs.SYSTEM_LANGUAGE -> Words.t("language.auto")
                "ru" -> Words.t("language.ru")
                else -> Words.t("language.en")
            }
            Row(
                Modifier.fillMaxWidth().heightIn(min = 44.dp)
                    .selectable(selected = languageChoice == value, role = Role.RadioButton, onClick = { AppPrefs.setLanguage(context, value) }),
                verticalAlignment = Alignment.CenterVertically,
            ) {
                RadioButton(selected = languageChoice == value, onClick = null)
                Text(label, style = MaterialTheme.typography.bodyLarge)
            }
        }
        Spacer(Modifier.height(8.dp))
        Text(Words.t("settings.theme"), fontSize = 15.sp)
        Hint(Words.t("settings.theme.help", "light" to paletteName(SystemLightPalette), "dark" to paletteName(SystemDarkPalette)))
        AppPrefs.THEMES.forEach { value ->
            val label = if (value == AppPrefs.SYSTEM_THEME) Words.t("settings.theme.system") else paletteName(value)
            Row(
                Modifier.fillMaxWidth().heightIn(min = 44.dp)
                    .selectable(selected = theme == value, role = Role.RadioButton, onClick = { AppPrefs.setTheme(context, value) }),
                verticalAlignment = Alignment.CenterVertically,
                horizontalArrangement = Arrangement.spacedBy(10.dp),
            ) {
                RadioButton(selected = theme == value, onClick = null)
                if (value == AppPrefs.SYSTEM_THEME) {
                    Row { Swatch(paletteById(SystemLightPalette)); Swatch(paletteById(SystemDarkPalette)) }
                } else {
                    Swatch(paletteById(value))
                }
                Text(label, style = MaterialTheme.typography.bodyLarge)
            }
        }
    }
}

/** A palette at a glance: its desk with its accent on it, framed by the current palette's edge. */
@Composable
private fun Swatch(p: Palette) {
    Box(
        Modifier.size(22.dp).background(p.tokens.bg).border(1.dp, tokens.lineStrong),
        contentAlignment = Alignment.Center,
    ) { Box(Modifier.size(8.dp).background(p.tokens.accent)) }
}

/** The engine process: the settings that are this app's own besides sharing and appearance. */
@Composable
private fun AppSettings(serverUp: Boolean) {
    val context = LocalContext.current
    Row(horizontalArrangement = Arrangement.spacedBy(12.dp)) {
        OutlinedButton(shape = Corner, onClick = { Engine.stop(context) }, enabled = serverUp, modifier = Modifier.weight(1f)) { Text(Words.t("engine.stop")) }
        OutlinedButton(shape = Corner, onClick = { Engine.start(context) }, enabled = !serverUp, modifier = Modifier.weight(1f)) { Text(Words.t("engine.start")) }
    }
    val hasLogs = EngineLog.files(context).isNotEmpty()
    OutlinedButton(
        shape = Corner,
        onClick = { EngineLog.share(context, Words.t("engine.log.shareTitle")) },
        enabled = hasLogs,
        modifier = Modifier.fillMaxWidth(),
    ) { Text(Words.t("engine.log.share")) }
    Hint(Words.t(if (hasLogs) "engine.log.help" else "engine.log.empty"))

/**
 * A palette's name, under the web's key `settings.theme.<id>`; an id the dictionary lacks reads as
 * itself, capitalised, rather than as its key.
 */
// words-family: settings.theme.
internal fun paletteName(id: String): String =
    Words.t("settings.theme.$id").takeIf { it != "settings.theme.$id" } ?: id.replaceFirstChar { it.uppercaseChar() }
