package io.bigmoeonedge.app

import io.bigmoeonedge.app.engine.ApiException
import io.bigmoeonedge.app.engine.apiFailureDiagnostic
import org.junit.Assert.assertFalse
import org.junit.Assert.assertTrue
import org.junit.Test

class ApiDiagnosticsTest {
    @Test
    fun dynamicConversationIdsAndQueryValuesAreNotLogged() {
        val secret = "private-conversation-identifier"
        val diagnostic = apiFailureDiagnostic(
            "GET",
            "/api/conversations/$secret/messages?api_key=$secret",
            125,
            ApiException(503, "server response contains $secret"),
        )

        assertTrue(diagnostic.contains("GET /api/conversations"))
        assertTrue(diagnostic.contains("HTTP 503"))
        assertTrue(diagnostic.contains("125ms"))
        assertFalse(diagnostic.contains(secret))
        assertFalse(diagnostic.contains("api_key"))
    }

    @Test
    fun onlyTheStableApiPrefixIsKeptForModelPaths() {
        val diagnostic = apiFailureDiagnostic(
            "DELETE",
            "/api/models/local/private-model-name/shard.gguf",
            9,
            java.net.SocketTimeoutException("sensitive detail"),
        )

        assertTrue(diagnostic.contains("DELETE /api/models"))
        assertTrue(diagnostic.contains("SocketTimeoutException"))
        assertFalse(diagnostic.contains("private-model-name"))
        assertFalse(diagnostic.contains("sensitive detail"))
    }

    @Test
    fun nonApiPathsDoNotProduceAnEmptyRoute() {
        val diagnostic = apiFailureDiagnostic("GET", "/", 0, java.io.IOException())
        assertTrue(diagnostic.contains("GET / failed"))
    }
}
