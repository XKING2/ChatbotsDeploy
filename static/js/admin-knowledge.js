(() => {
    "use strict";

    const API = "/admin/api/knowledge-base";
    const state = {
        documents: [],
        documentId: "",
        documentTree: null,
        documentSubheadingId: "",
        chunks: [],
        chunkOffset: 0,
        chunkLimit: 30,
        chunkTotal: 0,
        editingChunk: null,
        searchHistoryOffset: 0,
        searchHistoryLimit: 25,
        searchHistoryTotal: 0,
    };

    const $ = (selector, root = document) => root.querySelector(selector);
    const $$ = (selector, root = document) => [...root.querySelectorAll(selector)];

    async function api(path, options = {}) {
        const response = await fetch(`${API}${path}`, {
            credentials: "same-origin",
            ...options,
            headers: {
                ...(options.body ? { "Content-Type": "application/json" } : {}),
                ...(options.headers || {}),
            },
        });
        let data;
        try { data = await response.json(); }
        catch { throw new Error(`Server mengembalikan respons tidak valid (${response.status}).`); }
        if (!response.ok || data.success === false) {
            throw new Error(data.message || `Permintaan gagal (${response.status}).`);
        }
        return data;
    }

    function notify(icon, title, text = "") {
        if (window.Swal) return Swal.fire({ icon, title, text, confirmButtonColor: "#6544d8" });
        window.alert([title, text].filter(Boolean).join("\n\n"));
    }

    function setLoading(node, message) {
        if (!node) return;
        node.replaceChildren();
        const box = document.createElement("div");
        box.className = "ak-empty-state";
        box.textContent = message;
        node.append(box);
    }

    function appendCell(row, value, className = "") {
        const cell = document.createElement("td");
        if (className) cell.className = className;
        cell.textContent = value == null || value === "" ? "—" : String(value);
        row.append(cell);
        return cell;
    }

    function formatDate(value) {
        if (!value) return "—";
        const date = new Date(value);
        if (Number.isNaN(date.getTime())) return value;
        return new Intl.DateTimeFormat("id-ID", {
            dateStyle: "medium", timeStyle: "short", timeZone: "Asia/Makassar",
        }).format(date);
    }

    function formatBytes(bytes) {
        const value = Number(bytes || 0);
        if (value < 1024) return `${value} B`;
        if (value < 1024 * 1024) return `${(value / 1024).toFixed(1)} KB`;
        return `${(value / (1024 * 1024)).toFixed(2)} MB`;
    }

    function showView(name) {
        $$("[data-view-panel]").forEach(panel => {
            panel.classList.toggle("is-active", panel.dataset.viewPanel === name);
        });
        $$("[data-view]").forEach(button => {
            const active = button.dataset.view === name;
            button.classList.toggle("active", active);
            if (active) button.setAttribute("aria-current", "page");
            else button.removeAttribute("aria-current");
        });
        const titles = {
            overview: "Ringkasan Knowledge Base",
            editor: "Perbaikan Data Knowledge Base",
            upload: "Upload Dokumen",
            audit: "Riwayat Perubahan",
            "search-history": "Histori Pencarian",
            "knowledge-gaps": "Tinjauan Pertanyaan",
        };
        const title = $("#topbarTitle");
        if (title) title.textContent = titles[name] || "Dashboard Admin";
        if (name === "overview") refreshOverview();
        if (name === "editor") loadDocuments();
        if (name === "audit") loadAudit();
        if (name === "search-history") {
            loadSearchHistoryHeadings();
            loadSearchHistory();
        }
        if (name === "knowledge-gaps") {
            window.dispatchEvent(new Event("question-management:show"));
        }
        $("#adminApp")?.classList.remove("admin-sidebar-open");
        $("#adminMenuButton")?.setAttribute("aria-expanded", "false");
    }

    async function loadSummary() {
        const data = await api("/summary");
        const path = $("#databasePath");
        if (path) path.textContent = `${data.database} · ${formatBytes(data.database_size_bytes)}`;
        const c = data.counts;
        const totalEmbeddings = c.chunk_embeddings + c.heading_embeddings + c.subheading_embeddings + c.alias_embeddings;
        const values = [
            ["Dokumen PDF", c.documents, "File sumber yang terdaftar"],
            ["Heading", c.headings, "Master Heading"],
            ["Subheading", c.subheadings, "Master Subheading"],
            ["Chunks", c.chunks, "Konten hasil ekstraksi"],
            ["Embeddings", totalEmbeddings, "Seluruh tabel embedding"],
            ["Audit log", c.audit_logs, "Riwayat perubahan"],
        ];
        const grid = $("#statsGrid");
        if (grid) {
            grid.replaceChildren();
            values.forEach(([label, value, hint]) => {
                const card = document.createElement("article");
                card.className = "ak-stat-card";
                const a = document.createElement("span"); a.className = "ak-stat-label"; a.textContent = label;
                const b = document.createElement("strong"); b.className = "ak-stat-number"; b.textContent = Number(value).toLocaleString("id-ID");
                const d = document.createElement("span"); d.className = "ak-stat-hint"; d.textContent = hint;
                card.append(a, b, d); grid.append(card);
            });
        }
        return data;
    }

    async function loadDocuments() {
        const tbody = $("#overviewDocuments");
        const select = $("#documentSelect");
        if (tbody) tbody.innerHTML = '<tr><td colspan="6" class="ak-empty">Memuat dokumen…</td></tr>';
        try {
            const data = await api("/documents");
            state.documents = data.documents || [];
            if (select) {
                const current = state.documentId || select.value;
                select.replaceChildren(new Option("Pilih dokumen…", ""));
                state.documents.forEach(doc => select.add(new Option(doc.original_filename, doc.document_id)));
                if (current && state.documents.some(doc => doc.document_id === current)) select.value = current;
            }
            renderOverviewDocuments();
            return state.documents;
        } catch (error) {
            if (tbody) tbody.innerHTML = `<tr><td colspan="6" class="ak-empty"></td></tr>`;
            if (tbody) $(".ak-empty", tbody).textContent = error.message;
            notify("error", "Gagal memuat dokumen", error.message);
            return [];
        }
    }

    function renderOverviewDocuments() {
        const tbody = $("#overviewDocuments");
        if (!tbody) return;
        tbody.replaceChildren();
        if (!state.documents.length) {
            const row = document.createElement("tr");
            appendCell(row, "Belum ada dokumen.", "ak-empty").colSpan = 6;
            tbody.append(row); return;
        }
        state.documents.forEach(doc => {
            const row = document.createElement("tr");
            const nameCell = document.createElement("td");
            const name = document.createElement("div"); name.className = "ak-doc-name";
            const strong = document.createElement("strong"); strong.textContent = doc.original_filename;
            const small = document.createElement("span"); small.textContent = doc.file_path || doc.document_id;
            name.append(strong, small); nameCell.append(name); row.append(nameCell);
            const statusCell = document.createElement("td");
            const status = document.createElement("span"); status.className = `ak-status ${String(doc.status).toLowerCase()}`; status.textContent = doc.status; statusCell.append(status); row.append(statusCell);
            appendCell(row, doc.heading_occurrences);
            appendCell(row, doc.subheading_occurrences);
            appendCell(row, doc.chunk_count);
            const actionCell = document.createElement("td");
            const button = document.createElement("button"); button.type = "button"; button.className = "ak-row-button"; button.textContent = "Kelola data";
            button.addEventListener("click", () => openDocumentInEditor(doc.document_id));
            actionCell.append(button); row.append(actionCell);
            tbody.append(row);
        });
    }



    // KANIM_SEARCH_HISTORY_STATS_RUNTIME_FIX_V1
    async function loadSearchHistoryStats() {
        const statsRoot = $("#searchHistoryStats");
        if (!statsRoot) return;

        try {
            const response = await fetch("/admin/api/search-history?limit=1&offset=0", {
                credentials: "same-origin",
                headers: { "Accept": "application/json" },
            });
            let data;
            try {
                data = await response.json();
            } catch (_) {
                throw new Error(`Respons statistik tidak valid (${response.status}).`);
            }
            if (!response.ok || data.success === false) {
                throw new Error(data.message || `Gagal memuat statistik (${response.status}).`);
            }

            const stats = data.stats || {};
            const values = [
                ["searchHistoryTotal", stats.total, 0],
                ["searchHistoryFound", stats.found, 1],
                ["searchHistoryNotFound", stats.not_found, 2],
                ["searchHistoryFailed", stats.failed, 3],
            ];
            const numberNodes = statsRoot.querySelectorAll(".ak-stat-number");
            values.forEach(([id, value, index]) => {
                const node = statsRoot.querySelector(`#${id}`) || numberNodes[index];
                if (node) node.textContent = Number(value || 0).toLocaleString("id-ID");
            });
        } catch (error) {
            // Kegagalan endpoint histori tidak boleh merusak pemuatan dashboard.
            console.warn("Statistik histori pencarian belum dapat dimuat:", error);
        }
    }

    async function refreshOverview() {
        try { await Promise.all([loadSummary(), loadDocuments(), loadSearchHistoryStats()]); }
        catch (error) { notify("error", "Gagal memperbarui dashboard", error.message); }
    }

    async function openDocumentInEditor(documentId) {
        showView("editor");
        await loadDocuments();
        const select = $("#documentSelect");
        if (select) select.value = documentId;
        state.documentId = documentId;
        state.documentSubheadingId = "";
        state.chunkOffset = 0;
        await loadTree(documentId);
        setLoading($("#chunkList"), "Pilih Subheading untuk menampilkan chunk.");
        const caption = $("#chunkCaption"); if (caption) caption.textContent = "Pilih Subheading dari panel kiri";
    }

    async function loadTree(documentId) {
        const treeNode = $("#structureTree");
        setLoading(treeNode, "Memuat struktur dokumen…");
        if (!documentId) {
            setLoading(treeNode, "Pilih dokumen PDF untuk melihat Heading dan Subheading.");
            return;
        }
        try {
            const data = await api(`/documents/${encodeURIComponent(documentId)}/tree`);
            state.documentTree = data;
            const caption = $("#structureCaption");
            if (caption) caption.textContent = data.document.original_filename;
            const total = data.headings.reduce((sum, h) => sum + h.subheadings.length, 0);
            const count = $("#structureCount"); if (count) count.textContent = `${data.headings.length}H · ${total}SH`;
            renderTree(data.headings);
        } catch (error) {
            setLoading(treeNode, error.message);
            notify("error", "Gagal memuat struktur", error.message);
        }
    }

    function renderTree(headings) {
        const root = $("#structureTree");
        if (!root) return;
        root.replaceChildren();
        if (!headings.length) { setLoading(root, "Dokumen ini belum memiliki struktur Heading/Subheading."); return; }
        headings.forEach(heading => {
            const group = document.createElement("div"); group.className = "ak-tree-heading";
            const row = document.createElement("div"); row.className = "ak-tree-heading-row";
            const title = document.createElement("div"); title.className = "ak-tree-heading-title";
            title.textContent = `${heading.display_order}. ${heading.heading_text}`;
            row.append(title); group.append(row);
            const occurrence = document.createElement("div"); occurrence.className = "ak-tree-sub"; occurrence.style.cursor = "default";
            const occLabel = document.createElement("span"); occLabel.textContent = `Kemunculan #${heading.occurrence_no} · ${heading.subheadings.length} Subheading`;
            const pageLabel = document.createElement("small"); pageLabel.textContent = heading.page_start ? `hlm. ${heading.page_start}${heading.page_end && heading.page_end !== heading.page_start ? `–${heading.page_end}` : ""}` : "";
            occurrence.append(occLabel, pageLabel); group.append(occurrence);
            heading.subheadings.forEach(sub => {
                const button = document.createElement("button"); button.type = "button";
                button.className = `ak-tree-sub${state.documentSubheadingId === sub.document_subheading_id ? " is-selected" : ""}`;
                const label = document.createElement("span"); label.textContent = `↳ ${sub.subheading_text}`;
                const count = document.createElement("small"); count.textContent = `${sub.chunk_count} chunk`;
                button.append(label, count);
                button.addEventListener("click", () => {
                    state.documentSubheadingId = sub.document_subheading_id;
                    state.chunkOffset = 0;
                    renderTree(headings);
                    loadChunks();
                });
                group.append(button);
            });
            root.append(group);
        });
    }

    async function loadChunks() {
        const list = $("#chunkList");
        setLoading(list, "Memuat chunk…");
        const params = new URLSearchParams({ limit: state.chunkLimit, offset: state.chunkOffset });
        if (state.documentId) params.set("document_id", state.documentId);
        if (state.documentSubheadingId) params.set("document_subheading_id", state.documentSubheadingId);
        const q = $("#chunkSearch")?.value.trim(); if (q) params.set("q", q);
        try {
            const data = await api(`/chunks?${params.toString()}`);
            state.chunks = data.chunks || []; state.chunkTotal = data.total || 0;
            renderChunks();
        } catch (error) {
            setLoading(list, error.message);
            notify("error", "Gagal memuat chunk", error.message);
        }
    }

    function renderChunks() {
        const list = $("#chunkList");
        if (!list) return;
        list.replaceChildren();
        const count = $("#chunkCount"); if (count) count.textContent = state.chunkTotal.toLocaleString("id-ID");
        const from = state.chunkTotal ? state.chunkOffset + 1 : 0;
        const to = Math.min(state.chunkOffset + state.chunkLimit, state.chunkTotal);
        const info = $("#chunkPaginationInfo"); if (info) info.textContent = state.chunkTotal ? `Menampilkan ${from}–${to} dari ${state.chunkTotal} chunk` : "Tidak ada chunk";
        const prev = $("#prevChunksButton"); const next = $("#nextChunksButton");
        if (prev) prev.disabled = state.chunkOffset <= 0;
        if (next) next.disabled = state.chunkOffset + state.chunkLimit >= state.chunkTotal;
        const caption = $("#chunkCaption");
        if (caption) {
            const first = state.chunks[0];
            caption.textContent = first ? `${first.original_filename} · ${first.heading_text} / ${first.subheading_text}` : "Hasil pencarian chunk";
        }
        if (!state.chunks.length) { setLoading(list, "Tidak ada chunk yang cocok dengan pilihan atau kata kunci."); return; }

        state.chunks.forEach(chunk => {
            const card = document.createElement("article"); card.className = "ak-chunk-card";
            const meta = document.createElement("div"); meta.className = "ak-chunk-meta";
            const idx = document.createElement("span"); idx.className = "ak-chip"; idx.textContent = `CHUNK ${chunk.chunk_index}/${chunk.total_chunks}`;
            const page = document.createElement("span"); page.className = "ak-chip ak-chip-muted"; page.textContent = chunk.page_start ? `Halaman ${chunk.page_start}${chunk.page_end && chunk.page_end !== chunk.page_start ? `–${chunk.page_end}` : ""}` : "Halaman —";
            const emb = document.createElement("span"); emb.className = `ak-chip ${chunk.embedding_count ? "ak-chip-muted" : "ak-chip-warning"}`; emb.textContent = chunk.embedding_count ? `${chunk.embedding_count} embedding` : "Embedding belum tersedia";
            meta.append(idx, page, emb);
            const text = document.createElement("div"); text.className = "ak-chunk-text"; text.textContent = chunk.display_text;
            const footer = document.createElement("div"); footer.className = "ak-chunk-footer";
            const id = document.createElement("small"); id.textContent = `ID: ${chunk.chunk_id}`;
            if (!Number(chunk.embedding_count || 0)) {
                const rebuild = document.createElement("button");
                rebuild.type = "button";
                rebuild.className = "ak-row-button";
                rebuild.textContent = "Buat embedding";
                rebuild.addEventListener("click", () => rebuildChunkEmbedding(chunk, rebuild));
                footer.append(id, rebuild);
            } else {
                footer.append(id);
            }
            const edit = document.createElement("button"); edit.type = "button"; edit.className = "ak-row-button"; edit.textContent = "Perbaiki isi";
            edit.addEventListener("click", () => openChunkEditor(chunk));
            footer.append(edit); card.append(meta, text, footer); list.append(card);
        });
    }

    function openChunkEditor(chunk) {
        state.editingChunk = chunk;
        const dialog = $("#chunkEditorDialog");
        const textArea = $("#chunkText");
        const context = $("#chunkEditorContext");
        if (textArea) textArea.value = chunk.display_text || "";
        if (context) context.textContent = `${chunk.original_filename} · ${chunk.heading_text} / ${chunk.subheading_text} · Chunk ${chunk.chunk_index}/${chunk.total_chunks}`;
        if (typeof dialog?.showModal === "function") dialog.showModal();
        else notify("error", "Browser tidak mendukung editor", "Gunakan browser versi terbaru.");
    }

    async function saveChunk() {
        if (!state.editingChunk) return;
        const button = $("#saveChunkButton");
        const value = $("#chunkText")?.value || "";
        if (!value.trim()) { notify("warning", "Isi chunk kosong", "Masukkan teks sebelum menyimpan."); return; }
        button.disabled = true; button.textContent = "Menyimpan…";
        try {
            const data = await api(`/chunks/${encodeURIComponent(state.editingChunk.chunk_id)}`, {
                method: "PUT", body: JSON.stringify({ display_text: value }),
            });
            $("#chunkEditorDialog")?.close();
            await Promise.all([loadChunks(), loadSummary()]);
            const target = state.editingChunk || {};
            const embeddingStatus = data.embedding_created
                ? `dibuat ulang (${data.embedding_model || "model aktif"}, ${data.vector_dimension || "?"} dimensi)`
                : "sudah tersedia dan sesuai dengan teks terbaru";
            const detail = [
                `Dokumen: ${data.document || target.original_filename || "dokumen induk"}`,
                `Heading: ${data.heading || target.heading_text || "—"}`,
                `Subheading: ${data.subheading || target.subheading_text || "—"}`,
                `Chunk: ${data.chunk_index || target.chunk_index || "—"}`,
                `Panjang teks: ${data.old_text_length ?? "—"} → ${data.new_text_length ?? "—"} karakter`,
                `Embedding: ${embeddingStatus}`,
                `Embedding lama diinvalidasi: ${data.invalidated_embeddings ?? 0}`,
            ].join("\n");
            notify("success", "Berhasil disimpan", "Chunk dan embedding berhasil diperbarui.");
        } catch (error) { notify("error", "Gagal menyimpan chunk", error.message); }
        finally { button.disabled = false; button.textContent = "Simpan perubahan"; }
    }

    async function rebuildChunkEmbedding(chunk, button) {
        if (!chunk?.chunk_id) return;
        const originalText = button?.textContent || "Buat embedding";
        if (button) {
            button.disabled = true;
            button.textContent = "Membuat embedding…";
        }
        try {
            const data = await api(`/chunks/${encodeURIComponent(chunk.chunk_id)}/rebuild-embedding`, {
                method: "POST",
            });
            await Promise.all([loadChunks(), loadSummary()]);
            notify("success", "Embedding berhasil dibuat", data.message || "Vector embedding tersimpan di SQLite.");
        } catch (error) {
            notify("error", "Gagal membuat embedding", error.message);
        } finally {
            if (button) {
                button.disabled = false;
                button.textContent = originalText;
            }
        }
    }

    async function loadAudit() {
        const tbody = $("#auditRows");
        if (!tbody) return;
        tbody.innerHTML = '<tr><td colspan="5" class="ak-empty">Memuat riwayat perubahan…</td></tr>';
        try {
            const data = await api("/audit-logs?limit=100");
            tbody.replaceChildren();
            if (!data.logs.length) {
                const row = document.createElement("tr");
                const cell = appendCell(row, "Belum ada perubahan.", "ak-empty");
                cell.colSpan = 5;
                tbody.append(row);
                return;
            }

            data.logs.forEach(log => {
                const row = document.createElement("tr");
                row.className = log.entity_type === "chunks" ? "ak-audit-row-chunk" : "ak-audit-row-other";

                appendCell(row, formatDate(log.created_at));
                appendCell(row, log.actor_name || "Sistem");

                const locationCell = document.createElement("td");
                const location = document.createElement("div");
                location.className = "ak-audit-location";
                const documentName = document.createElement("span");
                documentName.className = "ak-audit-document";
                documentName.textContent = log.document_name || "Knowledge Base";
                location.append(documentName);
                if (log.heading_text) {
                    const heading = document.createElement("div");
                    heading.className = "ak-audit-heading";
                    heading.textContent = `Heading: ${log.heading_text}`;
                    location.append(heading);
                }
                if (log.subheading_text) {
                    const subheading = document.createElement("div");
                    subheading.className = "ak-audit-subheading";
                    subheading.textContent = `Subheading: ${log.subheading_text}`;
                    location.append(subheading);
                }
                if (log.chunk_index != null) {
                    const chunk = document.createElement("span");
                    chunk.className = "ak-audit-chunk";
                    chunk.textContent = `Chunk ${log.chunk_index}${log.total_chunks ? ` dari ${log.total_chunks}` : ""}`;
                    location.append(chunk);
                }
                if (!log.heading_text && !log.subheading_text && log.chunk_index == null) {
                    const summary = document.createElement("div");
                    summary.className = "ak-audit-subheading";
                    summary.textContent = log.description || "Perubahan pada Knowledge Base";
                    location.append(summary);
                }
                locationCell.append(location);
                row.append(locationCell);

                const changeCell = document.createElement("td");
                const change = document.createElement("div");
                change.className = "ak-audit-change";
                const action = document.createElement("strong");
                action.className = "ak-audit-action-label";
                action.textContent = log.action_label || "Perubahan data";
                const summary = document.createElement("p");
                summary.textContent = log.change_summary || log.description || "Perubahan tersimpan.";
                change.append(action, summary);

                if (log.entity_type === "chunks" && log.action === "UPDATE"
                    && (typeof log.old_text === "string" || typeof log.new_text === "string")) {
                    const details = document.createElement("details");
                    details.className = "ak-audit-diff";
                    const toggle = document.createElement("summary");
                    toggle.textContent = "Lihat isi sebelum & sesudah";
                    const before = document.createElement("div");
                    before.className = "ak-audit-diff-item";
                    const beforeLabel = document.createElement("strong");
                    beforeLabel.textContent = "Sebelum";
                    const beforeText = document.createElement("p");
                    beforeText.textContent = log.old_text || "(kosong)";
                    before.append(beforeLabel, beforeText);
                    const after = document.createElement("div");
                    after.className = "ak-audit-diff-item";
                    const afterLabel = document.createElement("strong");
                    afterLabel.textContent = "Sesudah";
                    const afterText = document.createElement("p");
                    afterText.textContent = log.new_text || "(kosong)";
                    after.append(afterLabel, afterText);
                    details.append(toggle, before, after);
                    change.append(details);
                }
                changeCell.append(change);
                row.append(changeCell);

                const versionCell = document.createElement("td");
                const version = document.createElement("span");
                version.className = `ak-audit-version${log.version_from != null && log.version_to != null && log.version_to > log.version_from ? " is-updated" : ""}`;
                version.textContent = log.version_label || "—";
                versionCell.append(version);
                row.append(versionCell);
                tbody.append(row);
            });
        } catch (error) {
            tbody.replaceChildren();
            const row = document.createElement("tr");
            const cell = appendCell(row, error.message, "ak-empty");
            cell.colSpan = 5;
            tbody.append(row);
        }
    }



    // KANIM_CHAT_SEARCH_HISTORY_PATCH_V1
    async function searchHistoryApi(path) {
        const response = await fetch(`/admin/api/search-history${path}`, {
            credentials: "same-origin",
        });
        let data;
        try { data = await response.json(); }
        catch { throw new Error(`Server mengembalikan respons tidak valid (${response.status}).`); }
        if (!response.ok || data.success === false) {
            throw new Error(data.message || `Permintaan gagal (${response.status}).`);
        }
        return data;
    }

    async function loadSearchHistoryHeadings() {
        const select = $("#searchHistoryHeadingFilter");
        if (!select) return;
        const selected = select.value;
        try {
            const data = await searchHistoryApi("/headings");
            select.replaceChildren(new Option("Semua Heading", ""));
            const unsearched = [];
            (data.headings || []).forEach(item => {
                const count = Number(item.search_count || 0);
                const suffix = count === 0 ? " · belum tercatat" : ` · ${count} pencarian`;
                select.add(new Option(`${item.heading_name}${suffix}`, item.heading_id));
                if (count === 0) unsearched.push(item.heading_name);
            });
            const unsearchedNode = $("#searchHistoryUnsearchedHeadings");
            if (unsearchedNode) {
                unsearchedNode.textContent = unsearched.length
                    ? unsearched.join(" · ")
                    : "Semua Heading sudah memiliki pencarian tercatat.";
            }
            if ([...select.options].some(option => option.value === selected)) {
                select.value = selected;
            }
        } catch (error) {
            notify("error", "Gagal memuat daftar Heading", error.message);
        }
    }

    // KANIM_SEARCH_HISTORY_SELECTED_HEADING_ONLY_V1
    // KANIM_SEARCH_HISTORY_PRIMARY_RETRIEVAL_V2
    function renderSearchHistory(records) {
        const tbody = $("#searchHistoryRows");
        if (!tbody) return;
        tbody.replaceChildren();

        if (!Array.isArray(records) || records.length === 0) {
            const row = document.createElement("tr");
            const cell = document.createElement("td");
            cell.className = "ak-empty";
            cell.colSpan = 5;
            cell.textContent = "Tidak ada histori yang cocok dengan filter.";
            row.append(cell);
            tbody.append(row);
            return;
        }

        const firstText = (...values) => {
            for (const value of values) {
                if (typeof value === "string" && value.trim()) return value.trim();
            }
            return "";
        };

        records.forEach(record => {
            const row = document.createElement("tr");
            appendCell(row, formatDate(record.created_at));
            appendCell(row, record.visitor || "Pengunjung");

            // Pertanyaan: buat cell kosong secara eksplisit agar tidak diberi placeholder "—".
            const questionCell = document.createElement("td");
            questionCell.className = "ak-search-history-question";
            const questionText = document.createElement("div");
            questionText.textContent = record.question || "(Pertanyaan kosong)";
            questionCell.append(questionText);
            if (record.effective_question && record.effective_question !== record.question) {
                const effective = document.createElement("small");
                effective.textContent = `Query lanjutan: ${record.effective_question}`;
                questionCell.append(effective);
            }
            row.append(questionCell);

            // Ambil hanya satu pasangan Heading/Subheading utama.
            const topicCell = document.createElement("td");
            topicCell.className = "ak-search-history-topics";
            const topics = Array.isArray(record.headings) ? record.headings : [];
            const topic = topics.find(item => item && item.selected)
                || topics.find(item => item && item.retrieved)
                || topics[0]
                || null;

            let subheadingValue = "";
            if (topic) {
                const rawSubheadings = topic.subheadings;
                if (Array.isArray(rawSubheadings)) {
                    const firstSubheading = rawSubheadings[0];
                    subheadingValue = typeof firstSubheading === "string"
                        ? firstSubheading
                        : firstText(firstSubheading?.subheading_name, firstSubheading?.name, firstSubheading?.facet);
                } else if (typeof rawSubheadings === "string") {
                    const raw = rawSubheadings.trim();
                    if (raw.startsWith("[")) {
                        try {
                            const parsed = JSON.parse(raw);
                            subheadingValue = Array.isArray(parsed)
                                ? (typeof parsed[0] === "string" ? parsed[0] : firstText(parsed[0]?.name, parsed[0]?.facet))
                                : "";
                        } catch (_) {
                            subheadingValue = raw;
                        }
                    } else {
                        subheadingValue = raw;
                    }
                }
            }

            const scope = String(record.query_scope || "").trim().toLowerCase();
            const status = String(record.status || "").trim().toLowerCase();
            const isGlobal = scope === "global";
            const isError = ["error", "search_error", "embedding_failed", "understanding_error"].includes(status);
            const isFound = record.found === true || record.found === 1 || String(record.found).toLowerCase() === "true";
            const isNotFound = !isFound && !isGlobal && !record.legacy && !isError;

            let headingName;
            let subheadingName;
            if (isGlobal) {
                headingName = "Global";
                subheadingName = "Global";
            } else if (record.legacy) {
                headingName = "Histori lama";
                subheadingName = "Metadata retrieval belum tersedia";
            } else if (isError) {
                headingName = "Tidak tersedia";
                subheadingName = "Retrieval gagal diproses";
            } else if (isNotFound) {
                headingName = "Tidak ditemukan";
                subheadingName = "Tidak ditemukan";
            } else {
                headingName = firstText(
                    topic?.heading_name,
                    topic?.heading,
                    record.primary_heading,
                    record.heading_name,
                    record.retrieved_heading,
                    record.heading
                ) || "Heading belum tercatat";
                subheadingName = firstText(
                    subheadingValue,
                    topic?.subheading_name,
                    topic?.subheading,
                    record.primary_subheading,
                    record.subheading_name,
                    record.retrieved_subheading,
                    record.subheading
                ) || "Subheading belum tercatat";
            }

            const heading = document.createElement("strong");
            heading.textContent = headingName;
            const subheading = document.createElement("small");
            subheading.className = "ak-search-history-subheading";
            subheading.textContent = `↳ ${subheadingName}`;
            topicCell.append(heading, subheading);
            row.append(topicCell);

            // Hasil tetap terpisah pada kolomnya sendiri. Isi Chunk tidak ditampilkan di tabel.
            const resultCell = document.createElement("td");
            const badge = document.createElement("span");
            badge.className = "ak-history-result";
            if (record.legacy) {
                badge.classList.add("is-legacy");
                badge.textContent = "Histori lama";
            } else if (isError) {
                badge.classList.add("is-error");
                badge.textContent = "Gangguan pencarian";
            } else if (isFound) {
                badge.classList.add("is-found");
                badge.textContent = "Ditemukan";
            } else if (status === "out_of_domain") {
                badge.classList.add("is-legacy");
                badge.textContent = "Di luar cakupan";
            } else {
                badge.classList.add("is-missing");
                badge.textContent = "Tidak ditemukan";
            }
            resultCell.append(badge);
            row.append(resultCell);
            tbody.append(row);
        });
    }

    async function loadSearchHistory() {
        const tbody = $("#searchHistoryRows");
        if (!tbody) return;
        setLoading(tbody, "Memuat histori pencarian…");
        const params = new URLSearchParams({
            limit: state.searchHistoryLimit,
            offset: state.searchHistoryOffset,
            heading_id: $("#searchHistoryHeadingFilter")?.value || "",
            result: $("#searchHistoryResultFilter")?.value || "all",
            q: $("#searchHistoryQuery")?.value.trim() || "",
        });
        try {
            const data = await searchHistoryApi(`?${params.toString()}`);
            state.searchHistoryTotal = Number(data.total || 0);
            renderSearchHistory(data.records || []);
            const stats = data.stats || {};
            const total = $("#searchHistoryTotal"); if (total) total.textContent = Number(stats.total || 0).toLocaleString("id-ID");
            const found = $("#searchHistoryFound"); if (found) found.textContent = Number(stats.found || 0).toLocaleString("id-ID");
            const missing = $("#searchHistoryNotFound"); if (missing) missing.textContent = Number(stats.not_found || 0).toLocaleString("id-ID");
            const failed = $("#searchHistoryFailed"); if (failed) failed.textContent = Number(stats.failed || 0).toLocaleString("id-ID");
            const from = state.searchHistoryTotal ? state.searchHistoryOffset + 1 : 0;
            const to = Math.min(state.searchHistoryOffset + state.searchHistoryLimit, state.searchHistoryTotal);
            const info = $("#searchHistoryPaginationInfo");
            if (info) info.textContent = state.searchHistoryTotal ? `Menampilkan ${from}–${to} dari ${state.searchHistoryTotal} pertanyaan` : "Tidak ada pertanyaan";
            const prev = $("#prevSearchHistoryButton"); if (prev) prev.disabled = state.searchHistoryOffset <= 0;
            const next = $("#nextSearchHistoryButton"); if (next) next.disabled = state.searchHistoryOffset + state.searchHistoryLimit >= state.searchHistoryTotal;
        } catch (error) {
            setLoading(tbody, error.message);
            notify("error", "Gagal memuat histori pencarian", error.message);
        }
    }


    function bindEvents() {
        $$('[data-view]').forEach(button => button.addEventListener("click", () => showView(button.dataset.view)));
        $$('[data-open-view]').forEach(button => button.addEventListener("click", () => showView(button.dataset.openView)));
        $("#refreshAllButton")?.addEventListener("click", refreshOverview);
        $("#refreshAuditButton")?.addEventListener("click", loadAudit);
        $("#refreshSearchHistoryButton")?.addEventListener("click", () => {
            loadSearchHistoryHeadings();
            loadSearchHistory();
        });
        $("#applySearchHistoryFilter")?.addEventListener("click", () => {
            state.searchHistoryOffset = 0;
            loadSearchHistory();
        });
        $("#searchHistoryQuery")?.addEventListener("keydown", event => {
            if (event.key === "Enter") {
                event.preventDefault();
                state.searchHistoryOffset = 0;
                loadSearchHistory();
            }
        });
        $("#searchHistoryHeadingFilter")?.addEventListener("change", () => {
            state.searchHistoryOffset = 0;
            loadSearchHistory();
        });
        $("#searchHistoryResultFilter")?.addEventListener("change", () => {
            state.searchHistoryOffset = 0;
            loadSearchHistory();
        });
        $("#prevSearchHistoryButton")?.addEventListener("click", () => {
            state.searchHistoryOffset = Math.max(0, state.searchHistoryOffset - state.searchHistoryLimit);
            loadSearchHistory();
        });
        $("#nextSearchHistoryButton")?.addEventListener("click", () => {
            state.searchHistoryOffset += state.searchHistoryLimit;
            loadSearchHistory();
        });
        $("#documentSelect")?.addEventListener("change", async event => {
            state.documentId = event.target.value;
            state.documentSubheadingId = "";
            state.chunkOffset = 0;
            await loadTree(state.documentId);
            if (!state.documentId) { setLoading($("#chunkList"), "Pilih dokumen dan Subheading untuk menampilkan chunk."); return; }
            setLoading($("#chunkList"), "Pilih Subheading dari panel kiri, atau gunakan pencarian.");
            const cap = $("#chunkCaption"); if (cap) cap.textContent = "Pilih Subheading dari panel kiri";
        });
        $("#searchChunksButton")?.addEventListener("click", () => { state.documentSubheadingId = ""; state.chunkOffset = 0; renderTree(state.documentTree?.headings || []); loadChunks(); });
        $("#chunkSearch")?.addEventListener("keydown", event => { if (event.key === "Enter") { event.preventDefault(); $("#searchChunksButton")?.click(); } });
        $("#prevChunksButton")?.addEventListener("click", () => { state.chunkOffset = Math.max(0, state.chunkOffset - state.chunkLimit); loadChunks(); });
        $("#nextChunksButton")?.addEventListener("click", () => { state.chunkOffset += state.chunkLimit; loadChunks(); });
        $("#saveChunkButton")?.addEventListener("click", saveChunk);
        // CONSOLE REPORT PATCH: upload overlay
        const uploadForm = $("#uploadForm");
        uploadForm?.addEventListener("submit", async event => {
            event.preventDefault();
            const fileInput = $("#document");
            const file = fileInput?.files?.[0];
            if (!file) {
                notify("warning", "Pilih PDF terlebih dahulu", "PDF update diperlukan untuk menentukan bagian yang akan diperbarui.");
                return;
            }
            const isPdf = file.type === "application/pdf" || file.name.toLowerCase().endsWith(".pdf");
            if (!isPdf) {
                notify("error", "Format tidak valid", "Silakan pilih dokumen PDF.");
                return;
            }

            const button = $("#uploadButton");
            const buttonLabel = button?.querySelector("span");
            const loadingOverlay = $("#ingestLoading");
            let data = null;
            let operationError = null;

            if (button) button.disabled = true;
            if (buttonLabel) buttonLabel.textContent = "Memproses partial update…";
            loadingOverlay?.classList.add("active");
            loadingOverlay?.setAttribute("aria-hidden", "false");
            document.body.classList.add("ak-ingest-busy");

            try {
                const file = fileInput?.files?.[0];
                if (!file) throw new Error("Pilih satu file PDF terlebih dahulu.");
                if (!file.name.toLowerCase().endsWith(".pdf") || file.size <= 0 || file.size > 50 * 1024 * 1024) {
                    throw new Error("PDF harus lebih dari 0 byte dan maksimal 50 MB.");
                }
                const signed = await window.KanimSupabaseUpload.upload(
                    file,
                    uploadForm.dataset.uploadUrl,
                    { filename: file.name, file_size_bytes: file.size },
                    percentage => {
                        if (buttonLabel) buttonLabel.textContent = `Mengunggah PDF ke Storage ${percentage}%`;
                    },
                );
                if (buttonLabel) buttonLabel.textContent = "Memverifikasi PDF dan memperbarui Knowledge Base…";
                const response = await fetch(uploadForm.action, {
                    method: "POST",
                    credentials: "same-origin",
                    headers: { "Content-Type": "application/json" },
                    body: JSON.stringify({
                        upload_id: signed.upload_id,
                        filename: file.name,
                        file_size_bytes: file.size,
                    }),
                });
                try { data = await response.json(); }
                catch { throw new Error(`Server mengembalikan respons tidak valid (${response.status}).`); }
                if (!response.ok || data.success === false) {
                    throw new Error(data.message || `Update gagal (${response.status}).`);
                }
                uploadForm.reset();
                fileInput?.dispatchEvent(new Event("change"));
                await Promise.all([loadSummary(), loadDocuments(), loadAudit()]);
                if (state.documentId) await loadTree(state.documentId);
            } catch (error) {
                operationError = error;
            } finally {
                // Tutup overlay SEBELUM SweetAlert ditampilkan agar tidak tertutup layer loading.
                loadingOverlay?.classList.remove("active");
                loadingOverlay?.setAttribute("aria-hidden", "true");
                document.body.classList.remove("ak-ingest-busy");
                if (button) button.disabled = false;
                if (buttonLabel) buttonLabel.textContent = "Terapkan Update ke Dokumen Induk";
            }

            if (operationError) {
                notify("error", "Gagal menerapkan update", operationError.message);
                return;
            }
            const summary = data?.result?.summary || {};
            const detail = [
                `Chunk baru: ${summary.chunks_created ?? 0}`,
                `diperbarui: ${summary.chunks_updated ?? 0}`,
                `tidak berubah: ${summary.chunks_unchanged ?? 0}`,
                `embedding baru: ${summary.embedding_vectors_generated ?? "—"}`,
                "dokumen baru: 0",
            ].join(" · ");
            notify("success", "Partial update berhasil", detail);
        });
        $("#closeChunkEditor")?.addEventListener("click", () => $("#chunkEditorDialog")?.close());
        $("#cancelChunkEdit")?.addEventListener("click", () => $("#chunkEditorDialog")?.close());
        $("#chunkEditorDialog")?.addEventListener("click", event => { if (event.target === event.currentTarget) event.currentTarget.close(); });
    }

    document.addEventListener("DOMContentLoaded", () => {
        bindEvents();
        refreshOverview();
    });
})();
