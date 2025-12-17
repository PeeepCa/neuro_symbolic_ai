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
}

export interface StatsResponse {
    knowledge_base?: {
        documents?: number;
        vectors?: number;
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
                show_thoughts: options.showThoughts ?? false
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
