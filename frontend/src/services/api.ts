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
