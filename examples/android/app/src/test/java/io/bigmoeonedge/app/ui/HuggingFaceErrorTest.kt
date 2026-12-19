package io.bigmoeonedge.app.ui

import io.bigmoeonedge.app.engine.ApiException
import io.bigmoeonedge.app.text.Words
import java.net.SocketTimeoutException
import java.net.UnknownHostException
import org.junit.Assert.assertEquals
import org.junit.Test

class HuggingFaceErrorTest {
    @Test
    fun httpErrorsAreLocalizedByStatusRatherThanServerWording() {
        Words.setLocale("ru")
        try {
            assertEquals(
                "Hugging Face отклонил токен доступа. Проверьте токен и повторите попытку.",
                huggingFaceError(ApiException(401, "bad credentials", "unauthorized")),
            )
            assertEquals(
                "Для этого репозитория требуется разрешение. Примите условия доступа на Hugging Face и повторите попытку с токеном.",
                huggingFaceError(ApiException(403, "forbidden", "gated")),
            )
            assertEquals(
                "Репозиторий или запрошенные файлы не найдены. Проверьте имя репозитория и наличие файлов GGUF.",
                huggingFaceError(ApiException(404, "not found", "not_found")),
            )
            assertEquals(
                "Hugging Face получил слишком много запросов. Подождите немного и повторите попытку.",
                huggingFaceError(ApiException(429, "rate limited", "rate_limit")),
            )
        } finally {
            Words.setLocale("en")
        }
    }

    @Test
    fun connectionErrorsAreLocalized() {
        Words.setLocale("ru")
        try {
            assertEquals(
                "Сервер Hugging Face слишком долго не отвечает. Проверьте соединение и повторите попытку.",
                huggingFaceError(SocketTimeoutException("Read timed out")),
            )
            assertEquals(
                "Не удалось подключиться к Hugging Face. Проверьте подключение к интернету и повторите попытку.",
                huggingFaceError(UnknownHostException("huggingface.co")),
            )
        } finally {
            Words.setLocale("en")
        }
    }
}
