(() => {
    "use strict";

    const API = "/admin/api/question-management";
    const state = {
        tab: "review",
        reviewItems: [],
        reviewOffset: 0,
        reviewTotal: 0,
        reviewSelectedId: "",
        answeredItems: [],
        answeredOffset: 0,
        answeredTotal: 0,
        answeredSelectedId: "",
        limit: 20,
    };

    const $ = (selector, root = document) => root.querySelector(selector);

    async function api(path, options = {}) {
        const response = await fetch(API + path, {
            credentials: "same-origin",
            ...options,
            headers: {
                ...(options.body ? { "Content-Type": "application/json" } : {}),
                ...(options.headers || {}),
            },
        });
        let data;
        try { data = await response.json(); }
        catch { throw new Error("Respons server tidak valid (" + response.status + ")."); }
        if (!response.ok || data.success === false) {
            throw new Error(data.message || "Permintaan gagal (" + response.status + ").");
        }
        return data;
    }

    function notify(icon, title, text = "") {
        if (window.Swal) {
            return window.Swal.fire({
                icon, title, text, confirmButtonColor: "#6544d8",
                customClass: { popup: "qm-alert" },
            });
        }
        window.alert([title, text].filter(Boolean).join("\n\n"));
    }

    function date(value) {
        if (!value) return "—";
        const parsed = new Date(value);
        return Number.isNaN(parsed.getTime()) ? String(value) :
            new Intl.DateTimeFormat("id-ID", {
                dateStyle: "medium", timeStyle: "short", timeZone: "Asia/Makassar",
            }).format(parsed);
    }

    function reasonLabel(code) {
        const labels = {
            DOMAIN_UNCERTAIN: "Cakupan pertanyaan belum pasti",
            OUT_OF_DOMAIN: "Di luar topik layanan imigrasi",
            PARTIAL_EVIDENCE: "Sebagian informasi belum didukung dokumen",
            RELATED_CONTEXT_ONLY: "Heading/Chunk terkait ditemukan, tetapi jawaban spesifik belum ada",
            NO_RELEVANT_CONTEXT: "Informasi tidak ditemukan dalam dokumen",
            EVIDENCE_NOT_SUFFICIENT: "Bukti belum cukup untuk menjawab",
        };
        return labels[code] || code || "Perlu pemeriksaan admin";
    }

    function typeLabel(type) {
        return type === "OUT_OF_DOMAIN" ? "Di luar domain" : "Belum pasti";
    }

    function statusLabel(status) {
        const labels = {
            PENDING: "Menunggu review",
            REVIEWING: "Sedang ditinjau",
            DATA_ADDED: "Data sudah ditambahkan",
            CANCELLED: "Dibatalkan",
        };
        return labels[status] || status || "—";
    }

    function badge(text, kind = "") {
        const node = document.createElement("span");
        node.className = "qm-badge" + (kind ? " qm-badge-" + kind : "");
        node.textContent = text || "—";
        return node;
    }

    function tableMessage(body, text, colspan) {
        if (!body) return;
        body.replaceChildren();
        const row = document.createElement("tr");
        const cell = document.createElement("td");
        cell.className = "ak-empty";
        cell.colSpan = colspan;
        cell.textContent = text;
        row.append(cell);
        body.append(row);
    }

    function makeCell(row, value, className = "") {
        const cell = document.createElement("td");
        cell.className = className;
        cell.textContent = value == null || value === "" ? "—" : String(value);
        row.append(cell);
        return cell;
    }

    function headingSummary(item) {
        const snapshot = item.retrieval_snapshot || {};
        const selected = snapshot.selected_headings || item.selected_headings || [];
        const chunks = (snapshot.selected_chunks && snapshot.selected_chunks.length)
            ? snapshot.selected_chunks
            : (snapshot.raw_candidate_chunks || []);
        const names = [];
        selected.forEach(entry => {
            if (entry && (entry.heading || entry.name)) names.push(entry.heading || entry.name);
        });
        chunks.forEach(entry => {
            if (entry && entry.heading) names.push(entry.heading);
        });
        return [...new Set(names)].slice(0, 3).join(", ") || "Tidak ditemukan";
    }

    function renderStats(data) {
        const grid = $("#qmStats");
        if (!grid) return;
        grid.replaceChildren();
        const cards = [
            ["Perlu ditinjau", data.needs_review, "Menunggu keputusan admin", "review"],
            ["Sudah terjawab", data.answered, "Bukti cukup dan jawaban berhasil dibuat", "answered"],
        ];
        cards.forEach(([label, value, hint, kind]) => {
            const card = document.createElement("article");
            card.className = "ak-stat-card qm-stat-card";
            const title = document.createElement("span");
            title.className = "ak-stat-label";
            title.textContent = label;
            const number = document.createElement("strong");
            number.className = "ak-stat-number";
            number.textContent = Number(value || 0).toLocaleString("id-ID");
            const sub = document.createElement("span");
            sub.className = "ak-stat-hint";
            sub.textContent = hint;
            card.dataset.kind = kind;
            card.append(title, number, sub);
            grid.append(card);
        });
        $("#qmReviewTabCount").textContent = Number(data.needs_review || 0).toLocaleString("id-ID");
        $("#qmAnsweredTabCount").textContent = Number(data.answered || 0).toLocaleString("id-ID");
    }

    async function loadSummary() {
        const data = await api("/summary");
        const path = $("#qmDatabasePath");
        if (path) path.textContent = data.database || "knowledge_base.sqlite3";
        renderStats(data);
    }

    function renderReviewRows(items) {
        const body = $("#qmReviewRows");
        body.replaceChildren();
        if (!items.length) {
            tableMessage(body, "Tidak ada pertanyaan pada filter ini.", 5);
            return;
        }
        items.forEach(item => {
            const row = document.createElement("tr");
            row.className = "qm-click-row";
            row.tabIndex = 0;
            if (item.review_id === state.reviewSelectedId) row.classList.add("is-selected");

            const questionCell = makeCell(row, "");
            const question = document.createElement("strong");
            question.className = "qm-question-text";
            question.textContent = item.question_text || "Pertanyaan tidak tersedia";
            const source = document.createElement("small");
            source.textContent = item.source_case_id ? "ID: " + item.source_case_id : item.source_type === "LIVE_CHAT" ? "Chat pengguna" : "Pertanyaan evaluasi";
            questionCell.append(question, source);

            const typeCell = makeCell(row, "");
            typeCell.append(badge(typeLabel(item.review_type), item.review_type === "OUT_OF_DOMAIN" ? "outside" : "uncertain"));
            const reason = document.createElement("small");
            reason.className = "qm-muted";
            reason.textContent = reasonLabel(item.reason_code);
            typeCell.append(reason);

            makeCell(row, headingSummary(item), "qm-heading-cell");
            const statusCell = makeCell(row, "");
            const statusKind = item.status === "CANCELLED" ? "muted" : item.status === "DATA_ADDED" ? "success" : "pending";
            statusCell.append(badge(statusLabel(item.status), statusKind));
            makeCell(row, date(item.created_at));
            row.addEventListener("click", () => selectReview(item.review_id));
            row.addEventListener("keydown", event => {
                if (event.key === "Enter" || event.key === " ") {
                    event.preventDefault();
                    selectReview(item.review_id);
                }
            });
            body.append(row);
        });
    }

    function renderPagination(prefix, offset, total) {
        const current = total ? Math.floor(offset / state.limit) + 1 : 0;
        const pages = Math.ceil(total / state.limit);
        const info = $("#" + prefix + "PageInfo");
        const prev = $("#" + prefix + "Prev");
        const next = $("#" + prefix + "Next");
        if (info) info.textContent = total ? `Halaman ${current} dari ${pages} · ${total} pertanyaan` : "Tidak ada data";
        if (prev) prev.disabled = offset <= 0;
        if (next) next.disabled = offset + state.limit >= total;
    }

    async function loadReviews() {
        const body = $("#qmReviewRows");
        tableMessage(body, "Memuat pertanyaan…", 5);
        const params = new URLSearchParams({
            limit: String(state.limit),
            offset: String(state.reviewOffset),
            status: $("#qmReviewStatus")?.value ?? "PENDING,REVIEWING",
        });
        const type = $("#qmReviewType")?.value || "";
        const query = $("#qmReviewSearch")?.value.trim() || "";
        if (type) params.set("type", type);
        if (query) params.set("q", query);
        const data = await api("/reviews?" + params.toString());
        state.reviewItems = data.questions || [];
        state.reviewTotal = Number(data.total || 0);
        renderReviewRows(state.reviewItems);
        renderPagination("qmReview", state.reviewOffset, state.reviewTotal);
        if (state.reviewSelectedId && !state.reviewItems.some(item => item.review_id === state.reviewSelectedId)) {
            state.reviewSelectedId = "";
            const detail = $("#qmReviewDetail");
            if (detail) detail.textContent = "Pilih salah satu pertanyaan untuk melihat detailnya.";
        }
    }

    function addText(parent, tag, className, value) {
        const node = document.createElement(tag);
        if (className) node.className = className;
        node.textContent = value == null || value === "" ? "—" : String(value);
        parent.append(node);
        return node;
    }

    function renderChunks(parent, snapshot) {
        const selected = (snapshot && snapshot.selected_chunks) || [];
        const chunks = selected.length
            ? selected
            : ((snapshot && snapshot.raw_candidate_chunks) || []);
        const wrap = document.createElement("div");
        wrap.className = "qm-chunks";
        addText(
            wrap,
            "h4",
            "",
            selected.length
                ? "Chunk yang dipilih untuk pemeriksaan bukti"
                : "Kandidat Chunk yang ditemukan tetapi tidak dipilih"
        );
        if (!chunks.length) {
            addText(wrap, "p", "qm-muted", "Tidak ada Chunk yang ditemukan oleh retrieval.");
        } else {
            chunks.slice(0, 8).forEach(chunk => {
                const card = document.createElement("article");
                card.className = "qm-chunk";
                const heading = [chunk.heading, chunk.subheading].filter(Boolean).join(" / ");
                addText(card, "strong", "", heading || "Heading tidak diketahui");
                const meta = [chunk.source, chunk.page_start ? "hal. " + chunk.page_start : "", typeof chunk.score === "number" ? "skor " + chunk.score.toFixed(3) : ""].filter(Boolean).join(" · ");
                addText(card, "small", "qm-muted", meta);
                addText(card, "p", "", chunk.excerpt || "Isi Chunk tidak tersedia.");
                wrap.append(card);
            });
        }
        parent.append(wrap);
    }

    function renderReviewDetail(item) {
        const panel = $("#qmReviewDetail");
        panel.replaceChildren();
        const top = document.createElement("div");
        top.className = "qm-detail-top";
        addText(top, "h3", "", item.question_text);
        const tags = document.createElement("div");
        tags.className = "qm-detail-tags";
        tags.append(
            badge(typeLabel(item.review_type), item.review_type === "OUT_OF_DOMAIN" ? "outside" : "uncertain"),
            badge(statusLabel(item.status), item.status === "CANCELLED" ? "muted" : item.status === "DATA_ADDED" ? "success" : "pending")
        );
        top.append(tags);
        panel.append(top);

        const info = document.createElement("div");
        info.className = "qm-reason";
        addText(info, "strong", "", "Mengapa masuk daftar ini?");
        addText(info, "p", "", reasonLabel(item.reason_code));
        panel.append(info);

        const answer = document.createElement("div");
        answer.className = "qm-answer";
        addText(answer, "h4", "", "Jawaban chatbot");
        addText(answer, "p", "", item.answer_text || "Chatbot tidak menghasilkan jawaban.");
        panel.append(answer);

        const snapshot = item.retrieval_snapshot || {};
        const headings = item.selected_headings || snapshot.selected_headings || [];
        if (headings.length) {
            const headingBox = document.createElement("div");
            headingBox.className = "qm-heading-list";
            addText(headingBox, "h4", "", "Heading yang terpilih");
            headings.forEach(entry => {
                addText(headingBox, "span", "qm-heading-pill", entry.heading || entry.name || JSON.stringify(entry));
            });
            panel.append(headingBox);
        }
        const aspects = document.createElement("div");
        aspects.className = "qm-aspects";
        if ((item.supported_aspects || []).length) {
            const supported = document.createElement("div");
            addText(supported, "h4", "", "Bagian yang didukung");
            addText(supported, "p", "", item.supported_aspects.join("; "));
            aspects.append(supported);
        }
        if ((item.unsupported_aspects || []).length) {
            const unsupported = document.createElement("div");
            addText(unsupported, "h4", "", "Bagian yang belum didukung");
            addText(unsupported, "p", "", item.unsupported_aspects.join("; "));
            aspects.append(unsupported);
        }
        if (aspects.childNodes.length) panel.append(aspects);
        renderChunks(panel, snapshot);

        const footer = document.createElement("div");
        footer.className = "qm-detail-actions";
        if (item.status === "PENDING") {
            const start = document.createElement("button");
            start.type = "button";
            start.className = "ak-button ak-button-light";
            start.textContent = "Mulai Review";
            start.addEventListener("click", () => applyAction(item.review_id, "REVIEW"));
            footer.append(start);
        }
        if (item.review_type === "UNCERTAIN" && item.status !== "CANCELLED" && item.status !== "DATA_ADDED") {
            const upload = document.createElement("button");
            upload.type = "button";
            upload.className = "ak-button ak-button-primary";
            upload.textContent = "Tambah / Perbarui Data";
            upload.addEventListener("click", openUploadView);
            footer.append(upload);
            const done = document.createElement("button");
            done.type = "button";
            done.className = "ak-button ak-button-light";
            done.textContent = "Tandai Data Sudah Ditambahkan";
            done.addEventListener("click", () => applyAction(item.review_id, "DATA_ADDED"));
            footer.append(done);
        }
        if (item.status !== "CANCELLED" && item.status !== "DATA_ADDED") {
            const cancel = document.createElement("button");
            cancel.type = "button";
            cancel.className = "ak-button ak-button-danger";
            cancel.textContent = "Batalkan Pertanyaan";
            cancel.addEventListener("click", () => applyAction(item.review_id, "CANCEL"));
            footer.append(cancel);
        }
        if (item.admin_note) addText(panel, "p", "qm-admin-note", "Catatan admin: " + item.admin_note);
        if (footer.childNodes.length) panel.append(footer);
        addText(panel, "small", "qm-muted", "Dicatat: " + date(item.created_at) + (item.reviewed_by_name ? " · Ditinjau: " + item.reviewed_by_name : ""));
    }

    async function selectReview(reviewId) {
        state.reviewSelectedId = reviewId;
        renderReviewRows(state.reviewItems);
        const panel = $("#qmReviewDetail");
        panel.textContent = "Memuat detail…";
        try {
            const data = await api("/reviews/" + encodeURIComponent(reviewId));
            renderReviewDetail(data.question);
        } catch (error) {
            panel.textContent = error.message;
        }
    }

    async function applyAction(reviewId, action) {
        let note = "";
        if (action === "CANCEL" && window.Swal) {
            const result = await window.Swal.fire({
                icon: "question",
                title: "Batalkan pertanyaan ini?",
                text: "Pertanyaan akan disimpan dalam riwayat dengan status Dibatalkan.",
                input: "text",
                inputLabel: "Catatan admin (opsional)",
                showCancelButton: true,
                confirmButtonText: "Batalkan",
                cancelButtonText: "Kembali",
                confirmButtonColor: "#b54747",
            });
            if (!result.isConfirmed) return;
            note = result.value || "";
        } else if (action === "DATA_ADDED" && window.Swal) {
            const result = await window.Swal.fire({
                icon: "question",
                title: "Data sudah ditambahkan?",
                text: "Pastikan dokumen resmi sudah diperbarui melalui menu Upload Dokumen.",
                input: "text",
                inputLabel: "Catatan sumber / perubahan (opsional)",
                showCancelButton: true,
                confirmButtonText: "Ya, tandai",
                cancelButtonText: "Kembali",
                confirmButtonColor: "#6544d8",
            });
            if (!result.isConfirmed) return;
            note = result.value || "";
        }
        try {
            await api("/reviews/" + encodeURIComponent(reviewId) + "/action", {
                method: "POST",
                body: JSON.stringify({ action, note }),
            });
            await Promise.all([loadSummary(), loadReviews()]);
            await selectReview(reviewId);
            notify("success", "Status pertanyaan diperbarui.");
        } catch (error) {
            notify("error", "Gagal memperbarui pertanyaan", error.message);
        }
    }

    function renderAnsweredRows(items) {
        const body = $("#qmAnsweredRows");
        body.replaceChildren();
        if (!items.length) {
            tableMessage(body, "Belum ada pertanyaan yang tercatat sebagai berhasil dijawab.", 4);
            return;
        }
        items.forEach(item => {
            const row = document.createElement("tr");
            row.className = "qm-click-row";
            row.tabIndex = 0;
            if (item.answered_id === state.answeredSelectedId) row.classList.add("is-selected");
            const q = makeCell(row, "");
            addText(q, "strong", "qm-question-text", item.question_text);
            addText(q, "small", "", item.source_case_id || (item.source_type === "LIVE_CHAT" ? "Chat pengguna" : "Pertanyaan evaluasi"));
            makeCell(row, headingSummary(item), "qm-heading-cell");
            const status = makeCell(row, "");
            status.append(badge("Bukti cukup", "success"));
            makeCell(row, date(item.created_at));
            row.addEventListener("click", () => selectAnswered(item.answered_id));
            row.addEventListener("keydown", event => {
                if (event.key === "Enter" || event.key === " ") {
                    event.preventDefault();
                    selectAnswered(item.answered_id);
                }
            });
            body.append(row);
        });
    }

    async function loadAnswered() {
        const body = $("#qmAnsweredRows");
        tableMessage(body, "Memuat pertanyaan…", 4);
        const params = new URLSearchParams({
            limit: String(state.limit),
            offset: String(state.answeredOffset),
        });
        const query = $("#qmAnsweredSearch")?.value.trim() || "";
        if (query) params.set("q", query);
        const data = await api("/answered?" + params.toString());
        state.answeredItems = data.questions || [];
        state.answeredTotal = Number(data.total || 0);
        renderAnsweredRows(state.answeredItems);
        renderPagination("qmAnswered", state.answeredOffset, state.answeredTotal);
        if (state.answeredSelectedId && !state.answeredItems.some(item => item.answered_id === state.answeredSelectedId)) {
            state.answeredSelectedId = "";
            $("#qmAnsweredDetail").textContent = "Pilih pertanyaan untuk melihat jawaban chatbot.";
        }
    }

    function renderAnsweredDetail(item) {
        const panel = $("#qmAnsweredDetail");
        panel.replaceChildren();
        const top = document.createElement("div");
        top.className = "qm-detail-top";
        addText(top, "h3", "", item.question_text);
        const tags = document.createElement("div");
        tags.className = "qm-detail-tags";
        tags.append(badge("Bukti cukup", "success"), badge("Jawaban dibuat", "success"));
        top.append(tags);
        panel.append(top);
        const answer = document.createElement("div");
        answer.className = "qm-answer";
        addText(answer, "h4", "", "Jawaban chatbot");
        addText(answer, "p", "", item.answer_text || "Teks jawaban tidak tersedia pada data lama.");
        panel.append(answer);
        const headings = item.selected_headings || [];
        if (headings.length) {
            const h = document.createElement("div");
            h.className = "qm-heading-list";
            addText(h, "h4", "", "Heading yang mendukung jawaban");
            headings.forEach(entry => addText(h, "span", "qm-heading-pill", entry.heading || entry.name || JSON.stringify(entry)));
            panel.append(h);
        }
        renderChunks(panel, item.retrieval_snapshot || {});
        addText(panel, "small", "qm-muted", "Dicatat: " + date(item.created_at));
    }

    async function selectAnswered(answeredId) {
        state.answeredSelectedId = answeredId;
        renderAnsweredRows(state.answeredItems);
        const item = state.answeredItems.find(entry => entry.answered_id === answeredId);
        if (item) renderAnsweredDetail(item);
        else $("#qmAnsweredDetail").textContent = "Pertanyaan tidak ditemukan.";
    }

    function openUploadView() {
        const link = $('[data-view="upload"]');
        if (link) link.click();
    }

    function setTab(tab) {
        state.tab = tab;
        const review = tab === "review";
        $("#qmReviewPanel").hidden = !review;
        $("#qmReviewDetailPanel").hidden = !review;
        $("#qmAnsweredPanel").hidden = review;
        $("#qmTabReview").classList.toggle("is-active", review);
        $("#qmTabAnswered").classList.toggle("is-active", !review);
        $("#qmTabReview").setAttribute("aria-selected", review ? "true" : "false");
        $("#qmTabAnswered").setAttribute("aria-selected", review ? "false" : "true");
        if (review) loadReviews().catch(error => notify("error", "Gagal memuat antrean", error.message));
        else loadAnswered().catch(error => notify("error", "Gagal memuat pertanyaan terjawab", error.message));
    }

    function bindEvents() {
        $("#qmRefreshButton")?.addEventListener("click", () => {
            Promise.all([loadSummary(), state.tab === "review" ? loadReviews() : loadAnswered()])
                .catch(error => notify("error", "Gagal memperbarui data", error.message));
        });
        $("#qmTabReview")?.addEventListener("click", () => setTab("review"));
        $("#qmTabAnswered")?.addEventListener("click", () => setTab("answered"));
        $("#qmApplyReviewFilter")?.addEventListener("click", () => {
            state.reviewOffset = 0;
            loadReviews().catch(error => notify("error", "Gagal mencari pertanyaan", error.message));
        });
        $("#qmApplyAnsweredFilter")?.addEventListener("click", () => {
            state.answeredOffset = 0;
            loadAnswered().catch(error => notify("error", "Gagal mencari pertanyaan", error.message));
        });
        $("#qmReviewSearch")?.addEventListener("keydown", event => {
            if (event.key === "Enter") $("#qmApplyReviewFilter").click();
        });
        $("#qmAnsweredSearch")?.addEventListener("keydown", event => {
            if (event.key === "Enter") $("#qmApplyAnsweredFilter").click();
        });
        $("#qmReviewPrev")?.addEventListener("click", () => {
            state.reviewOffset = Math.max(0, state.reviewOffset - state.limit);
            loadReviews().catch(error => notify("error", "Gagal memuat halaman", error.message));
        });
        $("#qmReviewNext")?.addEventListener("click", () => {
            state.reviewOffset += state.limit;
            loadReviews().catch(error => notify("error", "Gagal memuat halaman", error.message));
        });
        $("#qmAnsweredPrev")?.addEventListener("click", () => {
            state.answeredOffset = Math.max(0, state.answeredOffset - state.limit);
            loadAnswered().catch(error => notify("error", "Gagal memuat halaman", error.message));
        });
        $("#qmAnsweredNext")?.addEventListener("click", () => {
            state.answeredOffset += state.limit;
            loadAnswered().catch(error => notify("error", "Gagal memuat halaman", error.message));
        });
    }

    function refreshVisibleView() {
        if (!$("#qmStats")) return;
        Promise.all([
            loadSummary(),
            state.tab === "review" ? loadReviews() : loadAnswered(),
        ]).catch(error => notify("error", "Gagal memuat pengelolaan pertanyaan", error.message));
    }

    window.addEventListener("question-management:show", refreshVisibleView);

    document.addEventListener("DOMContentLoaded", () => {
        if (!$("#qmStats")) return;
        bindEvents();
        refreshVisibleView();
    });
})();
