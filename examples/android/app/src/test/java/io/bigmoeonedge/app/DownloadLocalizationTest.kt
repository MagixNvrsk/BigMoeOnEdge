package io.bigmoeonedge.app

import io.bigmoeonedge.app.data.freeSpaceRefusal
import io.bigmoeonedge.app.data.httpRefusal
import io.bigmoeonedge.app.text.Words
import org.junit.Assert.assertEquals
import org.junit.Assert.assertNull
import org.junit.Test

class DownloadLocalizationTest {
    @Test
    fun catalogDownloadRefusalsFollowTheSelectedLanguage() {
        Words.setLocale("ru")
        try {
            assertEquals(
                "Сервер ответил кодом HTTP 404: по этой ссылке нет доступного для загрузки файла.",
                httpRefusal(404),
            )
            assertEquals(
                "Для загрузки нужно ещё 1.0 KiB, но свободно только 512 B.",
                freeSpaceRefusal(1024, 512),
            )
            assertNull(httpRefusal(408))
            assertNull(httpRefusal(429))
        } finally {
            Words.setLocale("en")
        }
    }

    @Test
    fun catalogDownloadRefusalsHaveEnglishFallback() {
        Words.setLocale("en")
        assertEquals(
            "The host answered HTTP 404: the link does not identify a file it will serve.",
            httpRefusal(404),
        )
        assertEquals(
            "The download needs 1.0 KiB more, but only 512 B is free.",
            freeSpaceRefusal(1024, 512),
        )
    }
}
