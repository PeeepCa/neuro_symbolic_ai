const API_URL = 'http://localhost:8000';

export interface ChatResponse {
    success: boolean;
    intent?: string;
    result: any;
    thought?: string;
    error?: string;
}

export const sendMessage = async (message: string): Promise<ChatResponse> => {
    try {
        const response = await fetch(`${API_URL}/chat`, {
            method: 'POST',
            headers: {
                'Content-Type': 'application/json',
            },
            body: JSON.stringify({ message }),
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
