(() => {
    "use strict";

    const API = "/admin/api/knowledge-gaps";
    const state = { candidates: [], selectedGapId: "", offset: 0, limit: 20, total: 0 };

    const $ = (selector, root = document) => root.querySelector(selector);

    async function api(path, options = {}) {
        const isForm = options.body instanceof FormData;
        const response = await fetch(API + path, {
            credentials: "same-origin",
            ...options,
            headers: {
                ...(options.body && !isForm ? { "Content-Type": "application/json" } : {}),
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
        if (window.Swal) return window.Swal.fire({ icon, title, text, confirmButtonColor: "#6544d8" });
        window.alert([title, text].filter(Boolean).join("\n\n"));
    }

    function message(node, text, className = "ak-empty-state") {
        if (!node) return;
        node.replaceChildren();
        const item = document.createElement("div");
        item.className = className;
        item.textContent = text;
        node.append(item);
    }

    function tableMessage(body, text, colspan) {
        if (!body) return;
        body.replaceChildren();
        const row = document.createElement("tr");
        const td = document.createElement("td");
        td.className = "ak-empty";
        td.colSpan = colspan;
        td.textContent = text;
        row.append(td);
        body.append(row);
    }

    function cell(row, value, className = "") {
        const td = document.createElement("td");
        td.className = className;
        td.textContent = value == null || value === "" ? "—" : String(value);
        row.append(td);
        return td;
    }

    function date(value) {
        if (!value) return "—";
        const parsed = new Date(value);
        return Number.isNaN(parsed.getTime()) ? String(value) :
            new Intl.DateTimeFormat("id-ID", {
                dateStyle: "medium", timeStyle: "short", timeZone: "Asia/Makassar",
            }).format(parsed);
    }

    function bytes(value) {
        const n = Number(value || 0);
        return n < 1024 ? n + " B" :
            n < 1048576 ? (n / 1024).toFixed(1) + " KB" :
            (n / 1048576).toFixed(2) + " MB";
    }

    const typeLabels = {
        KNOWLEDGE_GAP: "Knowledge gap",
        RETRIEVAL_GAP: "Retrieval gap",
        CHUNK_INTEGRITY_ISSUE: "Chunk integrity",
        EVIDENCE_ANALYSIS_ISSUE: "Evidence analysis",
        DOMAIN_REVIEW: "Domain review",
    };
    const domainLabels = {
        IN_DOMAIN: "Dalam domain",
        UNCERTAIN: "Domain belum pasti",
        OUT_OF_DOMAIN: "Di luar domain",
        UNKNOWN: "Belum diketahui",
    };
    const evidenceLabels = {
        SUFFICIENT: "Bukti cukup",
        PARTIAL: "Bukti parsial",
        RELATED_CONTEXT_ONLY: "Konteks terkait",
        NO_RELEVANT_CONTEXT: "Tidak ada bukti relevan",
        NOT_EVALUATED: "Belum dievaluasi",
    };

    function badge(text, modifier = "") {
        const node = document.createElement("span");
        node.className = "kg-badge" + (modifier ? " " + modifier : "");
        node.textContent = text || "—";
        return node;
    }

    function stat(label, value, hint) {
        const card = document.createElement("article");
        card.className = "ak-stat-card";
        const a = document.createElement("span");
        a.className = "ak-stat-label";
        a.textContent = label;
        const b = document.createElement("strong");
        b.className = "ak-stat-number";
        b.textContent = Number(value || 0).toLocaleString("id-ID");
        const c = document.createElement("span");
        c.className = "ak-stat-hint";
        c.textContent = hint;
        card.append(a, b, c);
        return card;
    }

    async function loadSummary() {
        const data = await api("/summary");
        const path = $("#kgDatabasePath");
        if (path) path.textContent = data.database || "knowledge_base.sqlite3";
        const c = data.counts || {};
        const grid = $("#kgStats");
        if (grid) grid.replaceChildren(
            stat("Total pertanyaan", c.total_queries, "Tercatat di query_logs"),
            stat("Kandidat terbuka", c.open_candidates, "Menunggu tindak lanjut"),
            stat("Knowledge gap", c.knowledge_gaps, "Informasi sumber belum cukup"),
            stat("Retrieval gap", c.retrieval_gaps, "Kemungkinan masalah pencarian"),
            stat("Domain belum pasti", c.domain_reviews, "Perlu tinjauan cakupan"),
            stat("PDF menunggu review", c.pending_uploads, "Belum mengubah KB aktif")
        );
    }

    function renderCandidates(items) {
        const body = $("#kgCandidateRows");
        if (!body) return;
        body.replaceChildren();
        if (!items.length) {
            const row = document.createElement("tr");
            cell(row, "Belum ada kandidat yang cocok dengan filter.", "ak-empty").colSpan = 6;
            body.append(row);
            return;
        }
        items.forEach(item => {
            const row = document.createElement("tr");
            row.tabIndex = 0;
            if (item.gap_id === state.selectedGapId) row.classList.add("kg-selected-row");

            const questionCell = document.createElement("td");
            questionCell.className = "kg-question-cell";
            const question = document.createElement("strong");
            question.textContent = item.canonical_question || "Pertanyaan tidak tersedia";
            const topic = document.createElement("small");
            topic.textContent = item.topic_hint || item.gap_id;
            questionCell.append(question, topic);
            row.append(questionCell);

            const typeCell = document.createElement("td");
            typeCell.append(badge(typeLabels[item.gap_type] || item.gap_type));
            row.append(typeCell);

            const statusCell = document.createElement("td");
            statusCell.append(badge(domainLabels[item.domain_status] || item.domain_status));
            const sub = document.createElement("div");
            sub.className = "kg-secondary-badge";
            sub.append(badge(evidenceLabels[item.evidence_status] || item.evidence_status));
            statusCell.append(sub);
            row.append(statusCell);

            cell(row, item.occurrence_count);
            const review = document.createElement("td");
            review.append(badge(item.status, "status-" + String(item.status).toLowerCase()));
            row.append(review);
            cell(row, date(item.last_seen));

            const open = () => {
                state.selectedGapId = item.gap_id;
                renderCandidates(state.candidates);
                $("#kgStagingGapId").value = item.gap_id;
                loadDetail(item.gap_id);
            };
            row.addEventListener("click", open);
            row.addEventListener("keydown", event => {
                if (event.key === "Enter" || event.key === " ") {
                    event.preventDefault();
                    open();
                }
            });
            body.append(row);
        });
    }

    function updateCandidateSelect() {
        const select = $("#kgStagingGapId");
        if (!select) return;
        const selected = state.selectedGapId;
        select.replaceChildren(new Option("Pilih kandidat…", ""));
        state.candidates.forEach(item => {
            const q = String(item.canonical_question || "").slice(0, 85);
            select.add(new Option((typeLabels[item.gap_type] || item.gap_type) + " · " + q, item.gap_id));
        });
        select.value = selected;
    }

    async function loadCandidates() {
        const body = $("#kgCandidateRows");
        tableMessage(body, "Memuat kandidat…", 6);
        const params = new URLSearchParams({
            limit: String(state.limit),
            offset: String(state.offset),
            status: $("#kgStatusFilter")?.value || "",
            type: $("#kgTypeFilter")?.value || "",
            q: $("#kgQueryFilter")?.value.trim() || "",
        });
        try {
            const data = await api("/candidates?" + params.toString());
            state.candidates = data.candidates || [];
            state.total = Number(data.total || 0);
            if (state.selectedGapId && !state.candidates.some(x => x.gap_id === state.selectedGapId)) {
                state.selectedGapId = "";
            }
            renderCandidates(state.candidates);
            updateCandidateSelect();
            const from = state.total ? state.offset + 1 : 0;
            const to = Math.min(state.offset + state.limit, state.total);
            const info = $("#kgPaginationInfo");
            if (info) info.textContent = state.total ?
                "Menampilkan " + from + "–" + to + " dari " + state.total + " kandidat" : "Belum ada kandidat";
            $("#kgPrevButton").disabled = state.offset <= 0;
            $("#kgNextButton").disabled = state.offset + state.limit >= state.total;
            if (state.selectedGapId) await loadDetail(state.selectedGapId);
            else message($("#kgCandidateDetail"), "Pilih kandidat Knowledge Gap untuk melihat detailnya.");
        } catch (error) {
            tableMessage(body, error.message, 6);
            notify("error", "Gagal memuat kandidat", error.message);
        }
    }

    function section(title, content) {
        const wrapper = document.createElement("section");
        wrapper.className = "kg-detail-section";
        const heading = document.createElement("h3");
        heading.textContent = title;
        wrapper.append(heading, content);
        return wrapper;
    }

    function renderHistory(queries) {
        const wrap = document.createElement("div");
        wrap.className = "kg-history-list";
        if (!queries.length) {
            const text = document.createElement("p");
            text.textContent = "Belum ada pertanyaan yang tercatat.";
            wrap.append(text);
            return wrap;
        }
        queries.forEach(query => {
            const item = document.createElement("article");
            item.className = "kg-history-item";
            const meta = document.createElement("small");
            meta.textContent = date(query.created_at) + " · " +
                (domainLabels[query.domain_status] || query.domain_status) + " · " +
                (evidenceLabels[query.evidence_status] || query.evidence_status);
            const question = document.createElement("strong");
            question.textContent = query.question_text || "Pertanyaan tidak tersedia";
            const status = document.createElement("small");
            status.textContent = "Retrieval: " + (query.retrieval_status || "—") +
                " · Jawaban ditemukan: " + (query.response_found ? "Ya" : "Tidak");
            item.append(meta, question, status);

            const aspects = document.createElement("div");
            aspects.className = "kg-aspect-grid";
            [["Aspek didukung", query.supported_aspects], ["Aspek belum didukung", query.unsupported_aspects]]
                .forEach(([label, values]) => {
                    const box = document.createElement("div");
                    const title = document.createElement("strong");
                    title.textContent = label;
                    const content = document.createElement("span");
                    content.textContent = Array.isArray(values) && values.length ?
                        values.join(" · ") : "Belum tercatat";
                    box.append(title, content);
                    aspects.append(box);
                });
            item.append(aspects);
            wrap.append(item);
        });
        return wrap;
    }

    function renderReviews(reviews) {
        const wrap = document.createElement("div");
        wrap.className = "kg-review-history";
        if (!reviews.length) {
            const empty = document.createElement("p");
            empty.textContent = "Belum ada riwayat keputusan admin.";
            wrap.append(empty);
            return wrap;
        }
        reviews.forEach(review => {
            const item = document.createElement("article");
            item.className = "kg-review-history-item";
            const header = document.createElement("div");
            header.className = "kg-review-history-meta";
            header.textContent = date(review.created_at) + " · " + (review.admin_name || "Admin");
            const transition = document.createElement("strong");
            transition.textContent = [
                review.action || "REVIEW",
                review.old_status ? review.old_status + " → " : "",
                review.new_status || "",
            ].join(" ");
            const notes = document.createElement("p");
            notes.textContent = review.notes || "Tidak ada catatan.";
            item.append(header, transition, notes);
            wrap.append(item);
        });
        return wrap;
    }

    function renderEvidence(records) {
        const wrap = document.createElement("div");
        wrap.className = "kg-evidence-list";
        if (!records.length) {
            const p = document.createElement("p");
            p.textContent = "Tidak ada snapshot chunk retrieval.";
            wrap.append(p);
            return wrap;
        }
        records.forEach(record => {
            const snapshot = record.snapshot || {};
            const heading = document.createElement("strong");
            heading.textContent = "Snapshot " + date(record.created_at);
            wrap.append(heading);
            const chunks = Array.isArray(snapshot.chunks) ? snapshot.chunks : [];
            if (!chunks.length) {
                const p = document.createElement("p");
                p.textContent = "Tidak ada chunk relevan yang tersimpan.";
                wrap.append(p);
            }
            chunks.forEach(chunk => {
                const card = document.createElement("article");
                card.className = "kg-evidence-item";
                const provenance = document.createElement("div");
                provenance.className = "kg-evidence-provenance";
                provenance.textContent = [
                    chunk.heading, chunk.subheading, chunk.source,
                    chunk.page_start ? "Hal. " + chunk.page_start : "",
                    chunk.chunk_index ? "Chunk " + chunk.chunk_index : "",
                ].filter(Boolean).join(" · ") || "Provenance tidak lengkap";
                const excerpt = document.createElement("p");
                excerpt.textContent = chunk.excerpt || "(Cuplikan kosong)";
                card.append(provenance, excerpt);
                wrap.append(card);
            });
        });
        return wrap;
    }

    function reviewForm(candidate) {
        const wrap = document.createElement("div");
        wrap.className = "kg-review-form";
        const makeField = (labelText, control) => {
            const label = document.createElement("label");
            label.className = "ak-field";
            const title = document.createElement("span");
            title.textContent = labelText;
            label.append(title, control);
            wrap.append(label);
        };

        const status = document.createElement("select");
        status.id = "kgReviewStatus";
        [
            ["NEW", "Baru"], ["REVIEWING", "Sedang ditinjau"],
            ["READY_TO_UPDATE", "Siap diperbarui"],
            ["UPDATED_PENDING_VALIDATION", "Menunggu validasi ulang"],
            ["RESOLVED", "Selesai"], ["OUT_OF_SCOPE", "Di luar cakupan KB"],
            ["DUPLICATE", "Duplikat"], ["REJECTED", "Ditolak"],
        ].forEach(x => status.add(new Option(x[1], x[0])));
        status.value = candidate.status || "NEW";
        makeField("Status review", status);

        const type = document.createElement("select");
        type.id = "kgReviewType";
        [
            ["KNOWLEDGE_GAP", "Knowledge gap"], ["RETRIEVAL_GAP", "Retrieval gap"],
            ["CHUNK_INTEGRITY_ISSUE", "Chunk integrity issue"],
            ["EVIDENCE_ANALYSIS_ISSUE", "Evidence analysis issue"],
            ["DOMAIN_REVIEW", "Domain review"],
        ].forEach(x => type.add(new Option(x[1], x[0])));
        type.value = candidate.gap_type || "KNOWLEDGE_GAP";
        makeField("Klasifikasi masalah", type);

        const resolution = document.createElement("select");
        resolution.id = "kgResolutionType";
        resolution.add(new Option("Pilih jenis penyelesaian…", ""));
        [
            ["RESOLVED_BY_NEW_DOCUMENT", "Dokumen resmi baru ditambahkan"],
            ["RESOLVED_RETRIEVAL_FIX", "Perbaikan retrieval"],
            ["RESOLVED_EVIDENCE_RULE_FIX", "Perbaikan aturan pemeriksaan bukti"],
            ["OUT_OF_SCOPE", "Dinyatakan di luar cakupan"],
            ["DUPLICATE", "Digabung sebagai duplikat"],
        ].forEach(x => resolution.add(new Option(x[1], x[0])));
        resolution.value = candidate.resolution_type || "";
        makeField("Jenis penyelesaian (wajib jika Selesai)", resolution);

        const notes = document.createElement("textarea");
        notes.id = "kgReviewNotes";
        notes.rows = 3;
        notes.maxLength = 5000;
        notes.placeholder = "Catatan pemeriksaan atau referensi sumber resmi…";
        notes.value = candidate.review_notes || "";
        makeField("Catatan admin", notes);

        const actions = document.createElement("div");
        actions.className = "kg-review-actions";
        const assignLabel = document.createElement("label");
        assignLabel.className = "kg-assign-control";
        const assign = document.createElement("input");
        assign.type = "checkbox";
        assign.id = "kgAssignMe";
        const assignText = document.createElement("span");
        assignText.textContent = "Tugaskan kepada saya";
        assignLabel.append(assign, assignText);
        const save = document.createElement("button");
        save.type = "button";
        save.className = "ak-button ak-button-primary";
        save.id = "kgSaveReview";
        save.textContent = "Simpan hasil review";
        save.addEventListener("click", () => saveReview(candidate.gap_id));
        actions.append(assignLabel, save);
        wrap.append(actions);
        return wrap;
    }

    async function loadDetail(gapId) {
        const body = $("#kgCandidateDetail");
        message(body, "Memuat detail kandidat…");
        try {
            const data = await api("/candidates/" + encodeURIComponent(gapId));
            const item = data.candidate;
            body.replaceChildren();
            const summary = document.createElement("div");
            summary.className = "kg-detail-summary";
            const question = document.createElement("h3");
            question.textContent = item.canonical_question;
            const badges = document.createElement("div");
            badges.className = "kg-detail-badges";
            badges.append(
                badge(typeLabels[item.gap_type] || item.gap_type),
                badge(domainLabels[item.domain_status] || item.domain_status),
                badge(evidenceLabels[item.evidence_status] || item.evidence_status),
                badge(item.status)
            );
            const frequency = document.createElement("p");
            frequency.textContent = "Muncul " + item.occurrence_count + " kali · Pertama: " +
                date(item.first_seen) + " · Terakhir: " + date(item.last_seen);
            summary.append(question, badges, frequency);
            body.append(summary);
            body.append(section("Riwayat pertanyaan", renderHistory(data.queries || [])));
            body.append(section("Bukti retrieval tersimpan", renderEvidence(data.evidence || [])));
            body.append(section("Review dan keputusan admin", reviewForm(item)));
            body.append(section("Riwayat review admin", renderReviews(data.reviews || [])));
            const staged = document.createElement("p");
            staged.className = "kg-candidate-staged";
            staged.textContent = "Dokumen staging terkait: " + (data.staged_documents || []).length;
            body.append(staged);
        } catch (error) {
            message(body, error.message);
            notify("error", "Gagal memuat detail kandidat", error.message);
        }
    }

    async function saveReview(gapId) {
        const button = $("#kgSaveReview");
        const status = $("#kgReviewStatus").value;
        const resolution = $("#kgResolutionType").value;
        if (status === "RESOLVED" && !resolution) {
            notify("warning", "Jenis penyelesaian belum dipilih", "Pilih jenis penyelesaian sebelum menandai kandidat selesai.");
            return;
        }
        button.disabled = true;
        try {
            await api("/candidates/" + encodeURIComponent(gapId) + "/review", {
                method: "POST",
                body: JSON.stringify({
                    status: status,
                    gap_type: $("#kgReviewType").value,
                    resolution_type: resolution,
                    notes: $("#kgReviewNotes").value,
                    assign_to_me: $("#kgAssignMe").checked,
                }),
            });
            await Promise.all([loadSummary(), loadCandidates(), loadStaged()]);
            notify("success", "Review tersimpan", "Status dan catatan kandidat berhasil diperbarui.");
        } catch (error) {
            notify("error", "Gagal menyimpan review", error.message);
        } finally {
            button.disabled = false;
        }
    }

    async function loadStaged() {
        const body = $("#kgStagedRows");
        tableMessage(body, "Memuat antrean dokumen…", 6);
        try {
            const data = await api("/staged-documents");
            body.replaceChildren();
            const documents = data.documents || [];
            if (!documents.length) {
                const row = document.createElement("tr");
                cell(row, "Belum ada PDF staging.", "ak-empty").colSpan = 6;
                body.append(row);
                return;
            }
            documents.forEach(item => {
                const row = document.createElement("tr");
                const nameCell = document.createElement("td");
                const name = document.createElement("strong");
                name.className = "kg-staged-name";
                name.textContent = item.original_filename;
                const hash = document.createElement("small");
                hash.textContent = "SHA-256 " + String(item.file_sha256 || "").slice(0, 14) + "…";
                nameCell.append(name, hash);
                row.append(nameCell);
                cell(row, item.canonical_question || "Tidak dikaitkan");
                cell(row, bytes(item.file_size_bytes));
                const statusCell = document.createElement("td");
                statusCell.append(badge(item.status, "status-" + String(item.status).toLowerCase()));
                row.append(statusCell);
                cell(row, item.uploaded_by_name);
                const actions = document.createElement("td");
                if (item.status === "PENDING_REVIEW") {
                    const apply = document.createElement("button");
                    apply.className = "ak-row-button";
                    apply.type = "button";
                    apply.textContent = "Terapkan ke KB";
                    apply.addEventListener("click", () => applyStaged(item));
                    const reject = document.createElement("button");
                    reject.className = "ak-row-button kg-reject-button";
                    reject.type = "button";
                    reject.textContent = "Tolak";
                    reject.addEventListener("click", () => rejectStaged(item));
                    actions.append(apply, reject);
                } else {
                    actions.textContent = item.ingestion_batch_id || "—";
                }
                row.append(actions);
                body.append(row);
            });
        } catch (error) {
            tableMessage(body, error.message, 6);
        }
    }

    async function uploadStaged(event) {
        event.preventDefault();
        const form = $("#kgStagingForm");
        const file = $("#kgStagingFile")?.files?.[0];
        if (!file) return notify("warning", "Pilih PDF", "Pilih dokumen sumber resmi terlebih dahulu.");
        if (!file.name.toLowerCase().endsWith(".pdf") || file.size <= 0 || file.size > 50 * 1024 * 1024) {
            return notify("error", "File tidak valid", "PDF harus lebih dari 0 byte dan maksimal 50 MB.");
        }
        const button = $("#kgUploadButton");
        const originalLabel = button?.textContent || "Masukkan ke antrean review";
        if (button) button.disabled = true;
        try {
            const gapId = form?.querySelector('[name="gap_id"]')?.value || "";
            const signed = await window.KanimSupabaseUpload.upload(
                file,
                API + "/staged-documents/upload-url",
                { filename: file.name, file_size_bytes: file.size, gap_id: gapId },
                percentage => { if (button) button.textContent = `Mengunggah PDF ke Storage ${percentage}%`; },
            );
            if (button) button.textContent = "Memverifikasi PDF dan menyimpan antrean…";
            const data = await api("/staged-documents", {
                method: "POST",
                body: JSON.stringify({
                    staging_id: signed.staging_id,
                    filename: file.name,
                    file_size_bytes: file.size,
                    gap_id: gapId,
                }),
            });
            form.reset();
            await Promise.all([loadSummary(), loadStaged(), loadCandidates()]);
            notify("success", "PDF masuk antrean review", data.message);
        } catch (error) {
            notify("error", "Gagal mengunggah PDF", error.message);
        } finally {
            if (button) {
                button.disabled = false;
                button.textContent = originalLabel;
            }
        }
    }

    async function applyStaged(item) {
        const yes = window.confirm(
            "Terapkan \"" + item.original_filename + "\" ke dokumen induk Knowledge Base?\n\n" +
            "Pastikan PDF berasal dari sumber resmi. Bagian yang tidak terkait tetap dipertahankan."
        );
        if (!yes) return;
        try {
            const data = await api("/staged-documents/" + encodeURIComponent(item.staging_id) + "/apply", {
                method: "POST", body: JSON.stringify({}),
            });
            await Promise.all([loadSummary(), loadStaged(), loadCandidates()]);
            if (state.selectedGapId) await loadDetail(state.selectedGapId);
            notify("success", "Partial update berhasil", data.message);
        } catch (error) {
            notify("error", "Gagal menerapkan PDF", error.message);
        }
    }

    async function rejectStaged(item) {
        const reason = window.prompt("Alasan penolakan PDF (opsional):", "");
        if (reason === null) return;
        try {
            const data = await api("/staged-documents/" + encodeURIComponent(item.staging_id) + "/reject", {
                method: "POST", body: JSON.stringify({ reason: reason }),
            });
            await Promise.all([loadSummary(), loadStaged(), loadCandidates()]);
            notify("success", "PDF ditolak", data.message);
        } catch (error) {
            notify("error", "Gagal menolak PDF", error.message);
        }
    }

    async function refreshAll() {
        await Promise.all([loadSummary(), loadCandidates(), loadStaged()]);
    }

    function bind() {
        $('[data-view="knowledge-gaps"]')?.addEventListener("click", () => {
            const title = $("#topbarTitle");
            if (title) title.textContent = "Analisis Kebutuhan Informasi";
            refreshAll().catch(() => {});
        });
        $("#kgRefreshButton")?.addEventListener("click", () => refreshAll().catch(() => {}));
        $("#kgRefreshStaging")?.addEventListener("click", loadStaged);
        $("#kgApplyFilter")?.addEventListener("click", () => {
            state.offset = 0;
            loadCandidates();
        });
        $("#kgQueryFilter")?.addEventListener("keydown", event => {
            if (event.key === "Enter") {
                event.preventDefault();
                state.offset = 0;
                loadCandidates();
            }
        });
        ["kgStatusFilter", "kgTypeFilter"].forEach(id => {
            $("#" + id)?.addEventListener("change", () => {
                state.offset = 0;
                loadCandidates();
            });
        });
        $("#kgPrevButton")?.addEventListener("click", () => {
            state.offset = Math.max(0, state.offset - state.limit);
            loadCandidates();
        });
        $("#kgNextButton")?.addEventListener("click", () => {
            state.offset += state.limit;
            loadCandidates();
        });
        $("#kgStagingForm")?.addEventListener("submit", uploadStaged);
    }

    document.addEventListener("DOMContentLoaded", bind);
})();