/**
 * static/index.js
 * ────────────────
 * Frontend logic for Bajaj Manual RAG Portal.
 * Handles API requests, markdown parsing, health checks, and document uploading.
 */

document.addEventListener("DOMContentLoaded", () => {
    // API Endpoint Config (Redirects to backend port if using VS Code Live Server)
    const API_BASE = window.location.port === "5500" ? "http://localhost:8000" : "";

    // Elements
    const searchForm = document.getElementById("search-form");
    const searchInput = document.getElementById("search-input");
    const filterBike = document.getElementById("filter-bike");
    const filterSection = document.getElementById("filter-section");
    const loaderContainer = document.getElementById("loader-container");
    const resultsContainer = document.getElementById("results-container");
    
    const answerContent = document.getElementById("answer-content");
    const responseModelBadge = document.getElementById("response-model-badge");
    const rewrittenTagContainer = document.getElementById("rewritten-tag-container");
    const rewrittenQueryText = document.getElementById("rewritten-query-text");
    
    const tabBtns = document.querySelectorAll(".tab-btn");
    const tabContents = document.querySelectorAll(".tab-content");
    const sourceCount = document.getElementById("source-count");
    const sourcesList = document.getElementById("sources-list");
    
    // Ingestion Elements
    const ingestForm = document.getElementById("ingest-form");
    const ingestBike = document.getElementById("ingest-bike");
    const ingestSection = document.getElementById("ingest-section");
    const ingestFile = document.getElementById("ingest-file");
    const fileLabelText = document.getElementById("file-label-text");
    const uploadProgressContainer = document.getElementById("upload-progress-container");
    const uploadProgressFill = document.getElementById("upload-progress-fill");
    const uploadStatusText = document.getElementById("upload-status-text");
    const ingestSubmitBtn = document.getElementById("ingest-submit-btn");

    // Stats Elements
    const statVectorK = document.getElementById("stat-vector-k");
    const statBm25K = document.getElementById("stat-bm25-k");
    const statAfterFusion = document.getElementById("stat-after-fusion");
    const statAfterRerank = document.getElementById("stat-after-rerank");
    const statLlmModel = document.getElementById("stat-llm-model");
    const statEmbedModel = document.getElementById("stat-embed-model");
    const statProcessTime = document.getElementById("stat-process-time");

    // Toast Element
    const toast = document.getElementById("toast");

    // Initial Startup
    checkSystemHealth();
    setInterval(checkSystemHealth, 30000); // Check health every 30 seconds

    // Ingest PDF file selector label update
    ingestFile.addEventListener("change", (e) => {
        if (e.target.files.length > 0) {
            fileLabelText.textContent = e.target.files[0].name;
            fileLabelText.style.color = "#06b6d4"; // Cyan highlight
        } else {
            fileLabelText.textContent = "Select PDF Manual";
            fileLabelText.style.color = "";
        }
    });

    // Ingestion Form Submit Handler
    ingestForm.addEventListener("submit", async (e) => {
        e.preventDefault();
        
        const file = ingestFile.files[0];
        if (!file) {
            showToast("Please select a PDF file first.", "error");
            return;
        }

        const bikeVal = ingestBike.value;
        const sectionVal = ingestSection.value;
        
        const formData = new FormData();
        formData.append("file", file);
        formData.append("bike_model", bikeVal);
        formData.append("section", sectionVal);

        // Show progress UI
        uploadProgressContainer.classList.remove("hidden");
        uploadProgressFill.style.width = "10%";
        uploadStatusText.textContent = "Uploading PDF manual...";
        ingestSubmitBtn.disabled = true;
        ingestSubmitBtn.textContent = "Indexing...";

        try {
            // Simulated upload animation since fetch doesn't native progress easily without XMLHttpRequest
            let progressInterval = setInterval(() => {
                const curWidth = parseFloat(uploadProgressFill.style.width);
                if (curWidth < 85) {
                    uploadProgressFill.style.width = (curWidth + 8) + "%";
                }
            }, 400);

            const response = await fetch(`${API_BASE}/api/v1/ingest`, {
                method: "POST",
                body: formData
            });

            clearInterval(progressInterval);
            uploadProgressFill.style.width = "100%";

            const data = await response.json();
            
            if (response.ok) {
                showToast(`✅ Successfully indexed: ${data.chunks_indexed} chunks processed!`, "success");
                ingestForm.reset();
                fileLabelText.textContent = "Select PDF Manual";
                fileLabelText.style.color = "";
                setTimeout(() => {
                    uploadProgressContainer.classList.add("hidden");
                }, 2000);
                // Refresh system stats
                checkSystemHealth();
            } else {
                throw new Error(data.detail || "Ingestion failed");
            }
        } catch (error) {
            loggerError("Ingest failed", error);
            showToast(`Error: ${error.message}`, "error");
            uploadStatusText.textContent = "Failed to index manual.";
            uploadProgressFill.style.backgroundColor = "#ef4444";
        } finally {
            ingestSubmitBtn.disabled = false;
            ingestSubmitBtn.textContent = "Upload & Index";
        }
    });

    // Tab switcher
    tabBtns.forEach(btn => {
        btn.addEventListener("click", () => {
            tabBtns.forEach(b => b.classList.remove("active"));
            tabContents.forEach(c => c.classList.remove("active"));
            
            btn.classList.add("active");
            document.getElementById(`tab-${btn.dataset.tab}`).classList.add("active");
        });
    });

    // Quick suggestions chips
    document.querySelectorAll(".chip").forEach(chip => {
        chip.addEventListener("click", () => {
            searchInput.value = chip.dataset.query;
            searchForm.dispatchEvent(new Event("submit"));
        });
    });

    // Search Query Form Submit Handler
    searchForm.addEventListener("submit", async (e) => {
        e.preventDefault();
        
        const question = searchInput.value.trim();
        if (question.length < 3) {
            showToast("Question must be at least 3 characters long.", "error");
            return;
        }

        const bike = filterBike.value;
        const section = filterSection.value;

        // Reset UI state
        resultsContainer.classList.add("hidden");
        loaderContainer.classList.remove("hidden");

        const startTime = performance.now();

        try {
            const response = await fetch(`${API_BASE}/api/v1/query`, {
                method: "POST",
                headers: {
                    "Content-Type": "application/json"
                },
                body: JSON.stringify({
                    question: question,
                    bike_model: bike,
                    section: section,
                    include_sources: true
                })
            });

            const duration = Math.round(performance.now() - startTime);
            const data = await response.json();

            if (response.ok) {
                renderQueryResult(data, duration);
            } else {
                throw new Error(data.detail || "Query execution failed");
            }
        } catch (error) {
            loggerError("Search query failed", error);
            showToast(`Search failed: ${error.message}`, "error");
        } finally {
            loaderContainer.classList.add("hidden");
        }
    });

    // Functions
    async function checkSystemHealth() {
        const healthIndicator = document.getElementById("health-indicator");
        const healthStatusText = document.getElementById("health-status-text");
        const healthDetails = document.getElementById("health-details");
        const healthChunks = document.getElementById("health-chunks");
        const healthManuals = document.getElementById("health-manuals");
        const healthLlm = document.getElementById("health-llm");

        try {
            const response = await fetch(`${API_BASE}/api/v1/health`);
            const data = await response.json();
            
            if (response.ok && data.status === "healthy") {
                healthIndicator.className = "status-indicator pinging";
                healthStatusText.textContent = "Chroma DB Connected";
                healthChunks.textContent = data.total_chunks.toLocaleString();
                healthManuals.textContent = data.indexed_manuals;
                healthLlm.textContent = data.models.llm || "Gemini";
                healthDetails.classList.remove("hidden");
            } else {
                throw new Error("Unhealthy system report");
            }
        } catch (error) {
            healthIndicator.className = "status-indicator unhealthy";
            healthStatusText.textContent = "Server Connection Lost";
            healthDetails.classList.add("hidden");
        }
    }

    function renderQueryResult(data, jsDuration) {
        // Model badge
        responseModelBadge.textContent = data.bike_model === "all" ? "All Models" : data.bike_model;
        responseModelBadge.className = `model-badge tag-${data.bike_model}`;

        // Answer body parsing (custom markdown renderer)
        answerContent.innerHTML = parseMarkdown(data.answer);

        // Query expansion label
        if (data.rewritten_query && data.rewritten_query.toLowerCase() !== data.question.toLowerCase()) {
            rewrittenQueryText.textContent = data.rewritten_query;
            rewrittenTagContainer.classList.remove("hidden");
        } else {
            rewrittenTagContainer.classList.add("hidden");
        }

        // Sources list
        sourceCount.textContent = data.sources.length;
        sourcesList.innerHTML = "";
        
        if (data.sources.length === 0) {
            sourcesList.innerHTML = `
                <div class="card" style="text-align: center; color: var(--text-secondary); padding: 30px;">
                    No source documents were cited for this response.
                </div>
            `;
        } else {
            data.sources.forEach((source, idx) => {
                const percent = Math.min(100, Math.max(0, Math.round(source.relevance_score * 100)));
                const sourceItem = document.createElement("div");
                sourceItem.className = "card source-item";
                sourceItem.innerHTML = `
                    <div class="source-meta-row">
                        <div class="source-left">
                            <span class="source-index">${idx + 1}</span>
                            <div class="source-tags">
                                <span class="tag tag-model">${source.bike_model}</span>
                                <span class="tag tag-sec">${source.section}</span>
                                <span class="tag tag-page">Page ${source.page_number}</span>
                            </div>
                        </div>
                        <div class="score-container">
                            <span>Score: ${source.relevance_score.toFixed(4)}</span>
                            <div class="score-bar">
                                <div class="score-fill" style="width: ${percent}%"></div>
                            </div>
                        </div>
                    </div>
                    <pre class="source-content"><code>${escapeHTML(source.content.trim())}</code></pre>
                `;
                sourcesList.appendChild(sourceItem);
            });
        }

        // Render Stats
        statVectorK.textContent = data.retrieval_stats.vector_candidates;
        statBm25K.textContent = data.retrieval_stats.bm25_candidates;
        statAfterFusion.textContent = data.retrieval_stats.after_fusion;
        statAfterRerank.textContent = data.retrieval_stats.after_ranking;
        statLlmModel.textContent = data.retrieval_stats.llm_model;
        statEmbedModel.textContent = data.retrieval_stats.embedding_model;
        statProcessTime.textContent = `${jsDuration} ms`;

        // Reveal results panel
        resultsContainer.classList.remove("hidden");
        
        // Auto scroll to results
        resultsContainer.scrollIntoView({ behavior: "smooth", block: "start" });
    }

    // A robust parser that escapes HTML to avoid XSS and generates semantic tags
    function parseMarkdown(text) {
        if (!text) return "";
        
        // Step 1: Escape HTML to prevent XSS
        let html = escapeHTML(text);

        // Step 2: Handle block elements (Code blocks, Tables, Lists, Paragraphs)
        
        // Code blocks: ```javascript ... ```
        html = html.replace(/```(?:[a-zA-Z0-9]+)?\n([\s\S]*?)\n```/g, (match, code) => {
            return `<pre><code>${code}</code></pre>`;
        });

        // Tables: [TABLE]...[/TABLE] or markdown tables
        // If context has [TABLE] and [/TABLE] tags
        html = html.replace(/\[TABLE\]([\s\S]*?)\[\/TABLE\]/gi, (match, tableContent) => {
            return parseMarkdownTable(tableContent);
        });

        // Traditional Markdown Tables
        // Detect blocks of lines starting with |
        const lines = html.split("\n");
        let inTable = false;
        let tableLines = [];
        let newLines = [];

        for (let i = 0; i < lines.length; i++) {
            const line = lines[i].trim();
            if (line.startsWith("|") && line.endsWith("|")) {
                if (!inTable) {
                    inTable = true;
                    tableLines = [];
                }
                tableLines.push(line);
            } else {
                if (inTable) {
                    inTable = false;
                    newLines.push(parseMarkdownTable(tableLines.join("\n")));
                }
                newLines.push(lines[i]);
            }
        }
        if (inTable) {
            newLines.push(parseMarkdownTable(tableLines.join("\n")));
        }
        html = newLines.join("\n");

        // Lists: Unordered lists starting with * or -
        html = html.replace(/(?:^|\n)[*\-]\s+(.+)/g, (match, item) => {
            return `\n<ul><li>${item}</li></ul>`;
        });
        
        // Fix contiguous UL lists
        html = html.replace(/<\/ul>\s*<ul>/g, "");

        // Lists: Ordered lists starting with numbers: 1. or 2.
        html = html.replace(/(?:^|\n)\d+\.\s+(.+)/g, (match, item) => {
            return `\n<ol><li>${item}</li></ol>`;
        });

        // Fix contiguous OL lists
        html = html.replace(/<\/ol>\s*<ol>/g, "");

        // Paragraphs: double newlines
        // Make sure we don't wrap tables or lists in paragraphs
        const blocks = html.split(/\n\n+/);
        html = blocks.map(block => {
            const trimmed = block.trim();
            if (!trimmed) return "";
            if (trimmed.startsWith("<pre>") || trimmed.startsWith("<table>") || trimmed.startsWith("<ul>") || trimmed.startsWith("<ol>")) {
                return trimmed;
            }
            return `<p>${trimmed.replace(/\n/g, "<br>")}</p>`;
        }).filter(b => b !== "").join("");

        // Step 3: Inline markdown tags
        
        // Bold: **text**
        html = html.replace(/\*\*([\s\S]*?)\*\*/g, "<strong>$1</strong>");

        // Code: `code`
        html = html.replace(/`([^`]+)`/g, "<code>$1</code>");

        return html;
    }

    // Helper to render markdown table strings into HTML <table>
    function parseMarkdownTable(tableText) {
        const rows = tableText.trim().split("\n")
            .map(row => row.split("|").map(cell => cell.trim()).filter((c, i, arr) => i > 0 && i < arr.length - 1))
            .filter(row => row.length > 0);

        if (rows.length === 0) return "";

        let tableHtml = "<table><thead><tr>";
        
        // Header Row
        rows[0].forEach(cell => {
            tableHtml += `<th>${cell}</th>`;
        });
        tableHtml += "</tr></thead><tbody>";

        // Body Rows
        const startIndex = (rows.length > 1 && rows[1].every(cell => cell.match(/^:?-+:?$/))) ? 2 : 1;
        for (let i = startIndex; i < rows.length; i++) {
            tableHtml += "<tr>";
            rows[i].forEach(cell => {
                tableHtml += `<td>${cell}</td>`;
            });
            tableHtml += "</tr>";
        }
        
        tableHtml += "</tbody></table>";
        return tableHtml;
    }

    function escapeHTML(str) {
        return str
            .replace(/&/g, "&amp;")
            .replace(/</g, "&lt;")
            .replace(/>/g, "&gt;")
            .replace(/"/g, "&quot;")
            .replace(/'/g, "&#039;");
    }

    function showToast(message, type = "success") {
        toast.className = `toast ${type}`;
        toast.innerHTML = `
            <span class="toast-message">${message}</span>
        `;
        toast.classList.remove("hidden");

        // Auto hide
        setTimeout(() => {
            toast.classList.add("hidden");
        }, 4000);
    }

    function loggerError(context, err) {
        console.error(`[RAG Assist] ${context}:`, err);
    }
});
