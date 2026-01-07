const API_URL = 'http://localhost:8000';

export interface ChatResponse {
    success: boolean;
    intent?: string;
    result: any;
    thought?: string;
    model_name?: string;
    model_size?: number;  // Size in billions
    error?: string;
}

export interface SendMessageOptions {
    showThoughts?: boolean;
    history?: Array<{ role: string; content: string }>;
}

export interface StatsResponse {
    knowledge_base?: {
        total_vectors?: number;
        dimension?: number;
        index_type?: string;
        metadata_count?: number;
    };
    services?: {
        orchestrator?: string;
        ocr?: string;
        vision?: string;
    };
}

export const sendMessage = async (
    message: string,
    options: SendMessageOptions = {}
): Promise<ChatResponse> => {
    try {
        const response = await fetch(`${API_URL}/chat`, {
            method: 'POST',
            headers: {
                'Content-Type': 'application/json',
            },
            body: JSON.stringify({
                message,
                show_thoughts: options.showThoughts ?? false,
                history: options.history ?? []
            }),
        });

        if (!response.ok) {
            throw new Error(`Error: ${response.statusText}`);
        }

        return await response.json();
    } catch (error) {
        console.error("API Error:", error);
        throw error;
    }
};

export interface StreamCallbacks {
    onToken: (token: string) => void;
    onInfo?: (model: string, modelSize: number | null) => void;
    onDone?: (model: string, modelSize: number | null) => void;
    onError?: (error: string) => void;
}

export const sendMessageStream = async (
    message: string,
    options: SendMessageOptions = {},
    callbacks: StreamCallbacks
): Promise<void> => {
    try {
        // True streaming using SSE endpoint
        const response = await fetch(`${API_URL}/chat/stream`, {
            method: 'POST',
            headers: {
                'Content-Type': 'application/json',
            },
            body: JSON.stringify({
                message,
                show_thoughts: options.showThoughts ?? false,
                history: options.history ?? []
            }),
        });

        if (!response.ok) {
            throw new Error(`Error: ${response.statusText}`);
        }

        const reader = response.body?.getReader();
        if (!reader) throw new Error('No response body');

        const decoder = new TextDecoder();
        let buffer = '';
        let accumulated = '';

        while (true) {
            const { done, value } = await reader.read();
            if (done) break;

            buffer += decoder.decode(value, { stream: true });
            const lines = buffer.split('\n');
            buffer = lines.pop() || '';

            for (const line of lines) {
                if (line.startsWith('data: ')) {
                    try {
                        const data = JSON.parse(line.slice(6));
                        if (data.event === 'token' && data.token) {
                            accumulated += data.token;
                            callbacks.onToken(accumulated);
                        } else if (data.event === 'info' && data.model) {
                            callbacks.onInfo?.(data.model, data.model_size || null);
                        } else if (data.event === 'done' && data.model) {
                            callbacks.onDone?.(data.model, data.model_size || null);
                        } else if (data.event === 'error' && data.error) {
                            callbacks.onError?.(data.error);
                        }
                    } catch {
                        // Skip non-JSON lines
                    }
                }
            }
        }
    } catch (error) {
        console.error("Streaming API Error:", error);
        callbacks.onError?.(String(error));
    }
};

export const getStats = async (): Promise<StatsResponse> => {
    try {
        const response = await fetch(`${API_URL}/stats`);
        if (!response.ok) {
            throw new Error(`Error: ${response.statusText}`);
        }
        return await response.json();
    } catch (error) {
        console.error("Stats API Error:", error);
        throw error;
    }
};

export const checkHealth = async (): Promise<boolean> => {
    try {
        const response = await fetch(`${API_URL}/health`);
        return response.ok;
    } catch {
        return false;
    }
};

export interface LearnResponse {
    success: boolean;
    doc_id?: string;
    chunks?: number;
    error?: string;
}

export const learn = async (text: string): Promise<LearnResponse> => {
    try {
        const formData = new FormData();
        formData.append('text', text);

        const response = await fetch(`${API_URL}/learn`, {
            method: 'POST',
            body: formData,
        });

        if (!response.ok) {
            throw new Error(`Error: ${response.statusText}`);
        }

        return await response.json();
    } catch (error) {
        console.error("Learn API Error:", error);
        throw error;
    }
};

export interface SearchResponse {
    success: boolean;
    query: string;
    results: Array<{
        text: string;
        score: number;
        metadata?: any;
    }>;
}

export const search = async (query: string, topK: number = 5): Promise<SearchResponse> => {
    try {
        const response = await fetch(`${API_URL}/search`, {
            method: 'POST',
            headers: {
                'Content-Type': 'application/json',
            },
            body: JSON.stringify({ query, top_k: topK }),
        });

        if (!response.ok) {
            throw new Error(`Error: ${response.statusText}`);
        }

        return await response.json();
    } catch (error) {
        console.error("Search API Error:", error);
        throw error;
    }
};

export interface ToolsResponse {
    success: boolean;
    tools: Array<{
        name: string;
        schema?: any;
    }>;
}

export const listTools = async (): Promise<ToolsResponse> => {
    try {
        const response = await fetch(`${API_URL}/tools`);

        if (!response.ok) {
            throw new Error(`Error: ${response.statusText}`);
        }

        return await response.json();
    } catch (error) {
        console.error("Tools API Error:", error);
        throw error;
    }
};

export interface ReadFileResponse {
    success: boolean;
    file_path: string;
    content: string;
}

export const readFile = async (filePath: string): Promise<ReadFileResponse> => {
    try {
        const response = await fetch(`${API_URL}/read`, {
            method: 'POST',
            headers: {
                'Content-Type': 'application/json',
            },
            body: JSON.stringify({ file_path: filePath }),
        });

        if (!response.ok) {
            throw new Error(`Error: ${response.statusText}`);
        }

        return await response.json();
    } catch (error) {
        console.error("Read File API Error:", error);
        throw error;
    }
};

export interface ListDirectoryResponse {
    success: boolean;
    directory_path: string;
    items: Array<{
        name: string;
        is_dir: boolean;
        size?: number;
    }>;
}

export const listDirectory = async (directoryPath: string = "."): Promise<ListDirectoryResponse> => {
    try {
        const response = await fetch(`${API_URL}/list`, {
            method: 'POST',
            headers: {
                'Content-Type': 'application/json',
            },
            body: JSON.stringify({ directory_path: directoryPath }),
        });

        if (!response.ok) {
            throw new Error(`Error: ${response.statusText}`);
        }

        return await response.json();
    } catch (error) {
        console.error("List Directory API Error:", error);
        throw error;
    }
};

export interface IngestResponse {
    success: boolean;
    doc_id?: string;
    chunks?: number;
    error?: string;
}

export interface UploadResponse {
    success: boolean;
    filename: string;
    saved_filename: string;
    file_path: string;
    error?: string;
}

export const uploadFile = async (file: File): Promise<UploadResponse> => {
    try {
        const formData = new FormData();
        formData.append('file', file);

        const response = await fetch(`${API_URL}/upload`, {
            method: 'POST',
            body: formData,
        });

        if (!response.ok) {
            throw new Error(`Error: ${response.statusText}`);
        }

        return await response.json();
    } catch (error) {
        console.error("Upload File API Error:", error);
        throw error;
    }
};

export const ingestFile = async (file: File): Promise<IngestResponse> => {
    try {
        const formData = new FormData();
        formData.append('file', file);

        const response = await fetch(`${API_URL}/ingest`, {
            method: 'POST',
            body: formData,
        });

        if (!response.ok) {
            throw new Error(`Error: ${response.statusText}`);
        }

        return await response.json();
    } catch (error) {
        console.error("Ingest File API Error:", error);
        throw error;
    }
};

export interface ExtractTextResponse {
    success: boolean;
    text?: string;
    filename?: string;
    characters?: number;
    error?: string;
}

/**
 * Extract text from a document WITHOUT ingesting to the knowledge base.
 * Used for passing document content directly to AI for summarization, Q&A, etc.
 */
export const extractFileText = async (file: File): Promise<ExtractTextResponse> => {
    try {
        const formData = new FormData();
        formData.append('file', file);

        const response = await fetch(`${API_URL}/extract-text`, {
            method: 'POST',
            body: formData,
        });

        if (!response.ok) {
            throw new Error(`Error: ${response.statusText}`);
        }

        return await response.json();
    } catch (error) {
        console.error("Extract Text API Error:", error);
        throw error;
    }
};

export interface OCRResponse {
    success: boolean;
    text: string;
    segments?: string[];
    confidence?: number;
    error?: string;
}

export const performOCR = async (file: File): Promise<OCRResponse> => {
    try {
        const formData = new FormData();
        formData.append('file', file);

        const response = await fetch(`${API_URL}/ocr`, {
            method: 'POST',
            body: formData,
        });

        if (!response.ok) {
            throw new Error(`Error: ${response.statusText}`);
        }

        return await response.json();
    } catch (error) {
        console.error("OCR API Error:", error);
        throw error;
    }
};

export interface VisionDescribeResponse {
    success: boolean;
    description: string;
    inference_time?: number;
    total_time?: number;
    error?: string;
}

/**
 * Describe an image using vision-language model (InternVL2).
 * Use this for understanding image content (what's in the picture, describe, identify).
 */
export const describeImage = async (file: File, prompt?: string): Promise<VisionDescribeResponse> => {
    try {
        const formData = new FormData();
        formData.append('file', file);
        if (prompt) {
            formData.append('prompt', prompt);
        }

        const response = await fetch(`${API_URL}/vision/describe`, {
            method: 'POST',
            body: formData,
        });

        if (!response.ok) {
            throw new Error(`Error: ${response.statusText}`);
        }

        return await response.json();
    } catch (error) {
        console.error("Vision Describe API Error:", error);
        throw error;
    }
};

export interface ClearKBResponse {
    success: boolean;
    message?: string;
    error?: string;
}

export const clearKnowledgeBase = async (): Promise<ClearKBResponse> => {
    try {
        const response = await fetch(`${API_URL}/clear-kb`, {
            method: 'DELETE',
        });

        if (!response.ok) {
            throw new Error(`Error: ${response.statusText}`);
        }

        return await response.json();
    } catch (error) {
        console.error("Clear KB API Error:", error);
        throw error;
    }
};

export interface DeleteDocResponse {
    success: boolean;
    doc_id?: string;
    chunks_deleted?: number;
    error?: string;
}

export const deleteDocument = async (docId: string): Promise<DeleteDocResponse> => {
    try {
        const response = await fetch(`${API_URL}/documents/${encodeURIComponent(docId)}`, {
            method: 'DELETE',
        });

        if (!response.ok) {
            throw new Error(`Error: ${response.statusText}`);
        }

        return await response.json();
    } catch (error) {
        console.error("Delete Document API Error:", error);
        throw error;
    }
};

export interface DocumentInfo {
    doc_id: string;
    filename: string;
    chunks: number;
}

export interface ListDocsResponse {
    success: boolean;
    documents: DocumentInfo[];
    total: number;
}

export const listDocuments = async (): Promise<ListDocsResponse> => {
    try {
        const response = await fetch(`${API_URL}/documents`);

        if (!response.ok) {
            throw new Error(`Error: ${response.statusText}`);
        }

        return await response.json();
    } catch (error) {
        console.error("List Documents API Error:", error);
        throw error;
    }
};

export interface ReadDocumentResponse {
    success: boolean;
    response?: string;
    method: 'reader_adapter' | 'knowledge_base';
    adapter_used?: string;
    chunks?: number;
    processing_time?: number;
    error?: string;
}

export const readDocument = async (
    file: File,
    query: string = "",
    timeout: number = 60
): Promise<ReadDocumentResponse> => {
    try {
        const formData = new FormData();
        formData.append('file', file);
        formData.append('query', query);
        formData.append('timeout', timeout.toString());

        const response = await fetch(`${API_URL}/read-document`, {
            method: 'POST',
            body: formData,
        });

        if (!response.ok) {
            throw new Error(`Error: ${response.statusText}`);
        }

        return await response.json();
    } catch (error) {
        console.error("Read Document API Error:", error);
        throw error;
    }
};
