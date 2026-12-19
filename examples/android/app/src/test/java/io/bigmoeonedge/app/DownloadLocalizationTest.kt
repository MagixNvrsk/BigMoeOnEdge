package io.bigmoeonedge.app

import io.bigmoeonedge.app.data.downloadFailureMessage
import io.bigmoeonedge.app.data.freeSpaceRefusal
import io.bigmoeonedge.app.data.httpRefusal
import io.bigmoeonedge.app.data.SafImport
import java.io.FileNotFoundException
import java.io.IOException
import java.net.SocketException
import java.net.SocketTimeoutException
import java.net.UnknownHostException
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
    fun selectedFileImportFailuresAreLocalized() {
        Words.setLocale("ru")
        try {
            assertEquals(
                "Не удаётся получить доступ к выбранному файлу. Выберите его ещё раз и разрешите доступ, если Android запросит его.",
                SafImport.failureMessage(SecurityException()),
            )
            assertEquals(
                "Не удалось открыть выбранный файл. Выберите его ещё раз.",
                SafImport.failureMessage(FileNotFoundException()),
            )
            assertEquals(
                "Не удалось скопировать файл в папку моделей: disk full",
                SafImport.failureMessage(IOException("disk full")),
            )
        } finally {
            Words.setLocale("en")
        }
    }

    @Test
    fun unknownDownloadFailuresUseTheSelectedLanguage() {
        try {
            Words.setLocale("ru")
            assertEquals(
                "Загрузка не удалась по неизвестной причине. Проверьте подключение и свободное место, затем повторите попытку.",
                Words.t("download.error.unknown"),
            )
            assertEquals(
                "Загрузка остановилась: HTTP 503. Проверьте подключение к интернету и свободное место, затем нажмите «Продолжить».",
                Words.t("models.downloadFailed", "error" to "HTTP 503"),
            )

            Words.setLocale("en")
            assertEquals(
                "The download failed for an unknown reason. Check the connection and free space, then try again.",
                Words.t("download.error.unknown"),
            )
        } finally {
            Words.setLocale("en")
        }
    }

    @Test
    fun transientDownloadFailuresAreLocalizedAndKeepResumeGuidance() {
        try {
            Words.setLocale("ru")
            val expected = "Соединение с сервером модели прервалось. Проверьте интернет: загрузку можно продолжить с сохранённой части файла."
            assertEquals(expected, downloadFailureMessage(UnknownHostException("raw English message")))
            assertEquals(expected, downloadFailureMessage(SocketTimeoutException("Read timed out")))
            assertEquals(
                "Загрузка не удалась по неизвестной причине. Проверьте подключение и свободное место, затем повторите попытку.",
                downloadFailureMessage(IllegalStateException("untranslated backend detail")),
            )
            assertEquals(
                "Загрузка не удалась по неизвестной причине. Проверьте подключение и свободное место, затем повторите попытку.",
                downloadFailureMessage(IOException("disk full")),
            )

            Words.setLocale("en")
            assertEquals(
                "The connection to the model host was interrupted. Check the internet connection; the download can resume from the saved part.",
                downloadFailureMessage(SocketException("connection reset")),
            )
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
