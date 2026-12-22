package io.bigmoeonedge.app

import io.bigmoeonedge.app.engine.SseEvent
import io.bigmoeonedge.app.engine.SseParser
import io.bigmoeonedge.app.engine.ServerInfo
import kotlinx.coroutines.flow.update
import kotlinx.coroutines.flow.MutableStateFlow
import io.bigmoeonedge.app.engine.withServerInfoSnapshot
import io.bigmoeonedge.app.engine.EngineUi
import io.bigmoeonedge.app.engine.statusKind
import io.bigmoeonedge.app.engine.EngineStatusKind
import io.bigmoeonedge.app.engine.isCurrentEngineRequest
import io.bigmoeonedge.app.engine.isCurrentConfigRequest
import io.bigmoeonedge.app.engine.isCurrentParamsRequest
import io.bigmoeonedge.app.engine.isCurrentParamsRefreshContext
import io.bigmoeonedge.app.engine.shouldRefreshParamsAfterConfigChange
import io.bigmoeonedge.app.engine.shouldRefreshParamsAfterModelsRefresh
import org.json.JSONObject
import org.junit.Assert.assertTrue
import org.junit.Assert.assertEquals
import org.junit.Test

/** The event-stream rules the server's `/api/events` and chat stream rely on. */
class SseParserTest {
    @Test
    fun namedEventsWithOneDataLine() {
        val p = SseParser()
        val out = p.push("event: state\ndata: {\"a\":1}\n\nevent: token\ndata: {\"b\":2}\n\n")
        assertEquals(listOf(SseEvent("state", "{\"a\":1}"), SseEvent("token", "{\"b\":2}")), out)
    }

    @Test
    fun aChunkMaySplitALineAnywhere() {
        val p = SseParser()
        val out = p.push("data: hel") + p.push("lo\n") + p.push("\n")
        assertEquals(listOf(SseEvent("message", "hello")), out)
    }

    @Test
    fun crlfAcrossChunksIsOneTerminator() {
        val p = SseParser()
        val out = p.push("data: x\r") + p.push("\n\r\n")
        assertEquals(listOf(SseEvent("message", "x")), out)
    }

    @Test
    fun commentsAreKeepAlivesAndDataLinesJoin() {
        val p = SseParser()
        val out = p.push(": ping\n\ndata: a\ndata: b\n\n")
        assertEquals(listOf(SseEvent("message", "a\nb")), out)
    }

    @Test
    fun theDoneSentinelArrivesLikeAnyData() {
        val p = SseParser()
        assertEquals(listOf(SseEvent("message", "[DONE]")), p.push("data: [DONE]\n\n"))
    }

    @Test
    fun aPendingEventWithoutABlankLineIsDroppedAtTheEnd() {
        val p = SseParser()
        assertEquals(emptyList<SseEvent>(), p.push("data: tail"))
        assertEquals(emptyList<SseEvent>(), p.end())
    }
    @Test
    fun stateEventsCarryFreshPerDeviceDraftMemorySnapshots() {
        val parser = SseParser()
        val first = parser.push(
            "event: state\ndata: " + """{
              "version":"new","state":"ready",
              "draft_memory":{"available":true,"model_total_bytes":2048,
                "devices":[{"device":"GPU0","model_bytes":2048,"model_available":true}]}
            }""" + "\n\n"
        ).single()
        assertEquals("state", first.event)
        val firstInfo = ServerInfo.of(JSONObject(first.data))
        assertEquals(2048L, firstInfo.draftMemory?.devices?.single()?.modelBytes)
        assertTrue(firstInfo.draftMemory?.devices?.single()?.modelAvailable == true)

        val second = parser.push(
            "event: state\ndata: " + """{
              "version":"new","state":"ready",
              "draft_memory":{"available":true,"model_total_bytes":3073,
                "model_unclassified_bytes":25,
                "devices":[
                  {"device":"GPU0","model_bytes":2048,"model_available":true},
                  {"device":"unknown","model_bytes":25,"model_available":true}
                ]}
            }""" + "\n\n"
        ).single()
        val secondInfo = ServerInfo.of(JSONObject(second.data))
        assertEquals(listOf(2048L, 25L), secondInfo.draftMemory?.devices?.map { it.modelBytes })
        assertEquals(listOf("GPU0", "unknown"), secondInfo.draftMemory?.devices?.map { it.device })
        assertEquals(25L, secondInfo.draftMemory?.modelUnclassifiedBytes)
        assertTrue(secondInfo.draftMemory?.devices?.all { it.modelAvailable } == true)
        assertEquals(3073L, secondInfo.draftMemory?.modelTotalBytes)
    }
    @Test
    fun replacementLifecycleEventsDeliverIndependentSnapshotsIncludingErrorRecovery() {
        val parser = SseParser()
        val events = parser.push(
            "event: state\ndata: " + """{"version":"new","state":"ready","draft_memory":{"available":true,"devices":[{"device":"GPU0","model_bytes":2048,"model_available":true}]}}""" + "\n\n" +
            "event: state\ndata: " + """{"version":"new","state":"loading","model":null}""" + "\n\n" +
            "event: state\ndata: " + """{"version":"new","state":"error","model":null,"error":"open failed"}""" + "\n\n" +
            "event: state\ndata: " + """{"version":"new","state":"loading","model":null,"draft_memory":null}""" + "\n\n" +
            "event: state\ndata: " + """{"version":"new","state":"ready","model":{"name":"model-b.gguf"},"draft_memory":{"available":true,"devices":[{"device":"GPU1","model_bytes":4096,"model_available":true}]}}""" + "\n\n" +
            "event: state\ndata: " + """{"version":"new","state":"empty","model":null}""" + "\n\n"
        )

        assertEquals(listOf("ready", "loading", "error", "loading", "ready", "empty"), events.map {
            ServerInfo.of(JSONObject(it.data)).state
        })
        val snapshots = events.map { ServerInfo.of(JSONObject(it.data)) }
        assertEquals(listOf("GPU0"), snapshots[0].draftMemory?.devices?.map { it.device })
        assertTrue(snapshots[1].draftMemory == null)
        assertTrue(snapshots[2].draftMemory == null)
        assertTrue(snapshots[3].draftMemory == null)
        assertEquals(listOf("GPU1"), snapshots[4].draftMemory?.devices?.map { it.device })
        assertEquals(listOf(4096L), snapshots[4].draftMemory?.devices?.map { it.modelBytes })
        assertTrue(snapshots[5].draftMemory == null)
    }



    @Test
    fun stateFlowReplacesDraftMemoryAcrossReplacementAndRecovery() {
        val flow = MutableStateFlow(EngineUi())
        fun apply(json: String, now: Long) {
            val info = ServerInfo.of(JSONObject(json))
            flow.update { it.withServerInfoSnapshot(info, now) }
        }

        apply(
            """{"version":"new","state":"ready","model":{"name":"model-a.gguf"},"draft_memory":{"available":true,"devices":[{"device":"GPU0","model_bytes":2048,"model_available":true}]}}""",
            1_000L,
        )
        assertEquals(listOf("GPU0"), flow.value.info?.draftMemory?.devices?.map { it.device })
        assertTrue(flow.value.info?.ready == true)

        apply("""{"version":"new","state":"loading","model":null}""", 2_000L)
        assertEquals("loading", flow.value.info?.state)
        assertTrue(flow.value.info?.draftMemory == null)
        assertEquals(2_000L, flow.value.loadStartedAt)

        apply("""{"version":"new","state":"error","model":null,"error":"open failed"}""", 3_000L)
        assertEquals("error", flow.value.info?.state)
        assertTrue(flow.value.info?.draftMemory == null)

        apply(
            """{"version":"new","state":"ready","model":{"name":"model-b.gguf"},"draft_memory":{"available":true,"devices":[{"device":"GPU1","model_bytes":4096,"model_available":true}]}}""",
            4_000L,
        )
        assertEquals("ready", flow.value.info?.state)
        assertEquals(listOf("GPU1"), flow.value.info?.draftMemory?.devices?.map { it.device })
        assertEquals(listOf(4096L), flow.value.info?.draftMemory?.devices?.map { it.modelBytes })
    }


    @Test
    fun staleSessionAndSupersededRefreshResultsAreRejected() {
        // A's request finishes after B has become the active model session.
        assertTrue(!isCurrentEngineRequest(
            requestSession = 4L,
            currentSession = 5L,
            requestGeneration = 8L,
            currentGeneration = 8L,
        ))

        // Even in one session, a newer refresh supersedes an earlier request.
        assertTrue(!isCurrentEngineRequest(
            requestSession = 5L,
            currentSession = 5L,
            requestGeneration = 8L,
            currentGeneration = 9L,
        ))

        // Only the newest request in the active session may publish its result.
        assertTrue(isCurrentEngineRequest(
            requestSession = 5L,
            currentSession = 5L,
            requestGeneration = 9L,
            currentGeneration = 9L,
        ))
    }

    @Test
    fun supersededStaticRefreshCannotContinueIntoModelListRefresh() {
        // A reconnect starts a newer config read in the same server session.
        assertTrue(!isCurrentConfigRequest(7L, 7L, 20L, 21L))

        // A model-session transition also invalidates the earlier static snapshot.
        assertTrue(!isCurrentConfigRequest(7L, 8L, 21L, 21L))

        // The newest config snapshot may continue to refresh models.
        assertTrue(isCurrentConfigRequest(8L, 8L, 21L, 21L))
    }

    @Test
    fun configChangeRefreshesParamsBeforeFirstSnapshotOrWhenLoadTargetChanges() {
        assertTrue(shouldRefreshParamsAfterConfigChange(
            paramsAvailable = false,
            loadTargetChanged = false,
        ))
        assertTrue(shouldRefreshParamsAfterConfigChange(
            paramsAvailable = true,
            loadTargetChanged = true,
        ))
        assertTrue(!shouldRefreshParamsAfterConfigChange(
            paramsAvailable = true,
            loadTargetChanged = false,
        ))
    }

    @Test
    fun supersedingModelListRefreshPreservesPendingParameterRefreshIntent() {
        assertTrue(shouldRefreshParamsAfterModelsRefresh(
            paramsAvailable = false,
            refreshRequested = true,
        ))
        assertTrue(shouldRefreshParamsAfterModelsRefresh(
            paramsAvailable = true,
            refreshRequested = false,
        ))
        assertTrue(!shouldRefreshParamsAfterModelsRefresh(
            paramsAvailable = false,
            refreshRequested = false,
        ))
    }

    @Test
    fun parameterRefreshRetryStopsWhenSessionOrConfigChanges() {
        assertTrue(isCurrentParamsRefreshContext(5L, 5L, 13L, 13L))
        assertTrue(!isCurrentParamsRefreshContext(5L, 6L, 13L, 13L))
        assertTrue(!isCurrentParamsRefreshContext(5L, 5L, 13L, 14L))
    }

    @Test
    fun parameterRefreshRequiresCurrentSessionRequestAndConfig() {
        // A config SSE or mutation supersedes parameters fetched from the prior config.
        assertTrue(!isCurrentParamsRequest(
            requestSession = 5L,
            currentSession = 5L,
            requestGeneration = 9L,
            currentGeneration = 9L,
            requestConfigGeneration = 12L,
            currentConfigGeneration = 13L,
        ))

        // Session changes and newer parameter refreshes still invalidate the result.
        assertTrue(!isCurrentParamsRequest(5L, 6L, 9L, 9L, 13L, 13L))
        assertTrue(!isCurrentParamsRequest(5L, 5L, 9L, 10L, 13L, 13L))

        // A session transition and a config event together invalidate the same response.
        assertTrue(!isCurrentParamsRequest(5L, 6L, 10L, 10L, 13L, 14L))

        // Only a response matching all three generations may be published.
        assertTrue(isCurrentParamsRequest(5L, 5L, 10L, 10L, 13L, 13L))
    }

    @Test
    fun statusLineUsesCurrentSnapshotAndKeepsExistingPrecedence() {
        fun state(json: String, vararg flags: Pair<String, Any?>): EngineUi {
            var ui = EngineUi(serverUp = true, info = ServerInfo.of(JSONObject(json)))
            for ((key, value) in flags) {
                ui = when (key) {
                    "measuring" -> ui.copy(measuring = value as Boolean)
                    "stopped" -> ui.copy(stopped = value as String)
                    else -> error("Unknown test flag: $key")
                }
            }
            return ui
        }

        val error = state("""{"version":"new","state":"error","model":null,"error":"replacement failed"}""",
            "stopped" to EngineUi.STOPPED_LOAD)
        assertEquals(EngineStatusKind.ERROR, error.statusKind(false, false))

        val loading = state("""{"version":"new","state":"loading","model":null}""")
        assertEquals(EngineStatusKind.LOADING, loading.statusKind(false, false))

        val empty = state("""{"version":"new","state":"empty","model":null}""")
        assertEquals(EngineStatusKind.NO_MODEL, empty.statusKind(false, false))

        val ready = state("""{"version":"new","state":"ready","model":{"name":"model-b.gguf"},"generating":true}""")
        assertEquals(EngineStatusKind.GENERATING, ready.statusKind(false, false))
        assertEquals(EngineStatusKind.HIDDEN, ready.statusKind(true, true))

        val measuring = ready.copy(measuring = true)
        assertEquals(EngineStatusKind.MEASURING, measuring.statusKind(false, false))
        assertEquals(EngineStatusKind.STOPPED_LOAD,
            ready.copy(stopped = EngineUi.STOPPED_LOAD).statusKind(false, false))
    }

}
