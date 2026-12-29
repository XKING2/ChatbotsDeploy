/* Shared direct-to-Supabase PDF uploader. Never expose a Supabase secret key here. */
(() => {
    "use strict";

    async function upload(file, initUrl, metadata, onProgress) {
        if (!file) throw new Error("Pilih satu file PDF terlebih dahulu.");
        if (!window.tus || typeof window.tus.Upload !== "function") {
            throw new Error("Komponen resumable uploader belum berhasil dimuat. Muat ulang halaman admin.");
        }
        const response = await fetch(initUrl, {
            method: "POST",
            credentials: "same-origin",
            headers: { "Content-Type": "application/json" },
            body: JSON.stringify(metadata || {}),
        });
        let signed;
        try { signed = await response.json(); }
        catch { throw new Error(`Server mengembalikan respons tidak valid (${response.status}).`); }
        if (!response.ok || signed.success === false) {
            throw new Error(signed.message || `Gagal menyiapkan upload (${response.status}).`);
        }

        await new Promise((resolve, reject) => {
            const uploader = new window.tus.Upload(file, {
                endpoint: signed.endpoint,
                headers: { "apikey": signed.publishable_key, "x-signature": signed.upload_token },
                metadata: {
                    bucketName: signed.bucket_name,
                    objectName: signed.object_path,
                    contentType: "application/pdf",
                    cacheControl: "3600",
                },
                chunkSize: 6 * 1024 * 1024,
                retryDelays: [0, 3000, 5000, 10000, 20000],
                uploadDataDuringCreation: true,
                removeFingerprintOnSuccess: true,
                storeFingerprintForResuming: false,
                onError: reject,
                onProgress: (uploaded, total) => {
                    if (typeof onProgress === "function") {
                        onProgress(total > 0 ? Math.round((uploaded / total) * 100) : 0);
                    }
                },
                onSuccess: resolve,
            });
            uploader.start();
        });
        return signed;
    }

    window.KanimSupabaseUpload = Object.freeze({ upload });
})();
