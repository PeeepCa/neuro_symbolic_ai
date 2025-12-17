import { useState } from 'react';
import { sendMessage } from '../services/api';

interface ChatInputProps {
    onSendMessage: (role: 'user' | 'assistant' | 'system', content: string, thought?: string, modelInfo?: { name?: string; size?: number }) => void;
    isLoading: boolean;
    setIsLoading: (loading: boolean) => void;
    showThoughts: boolean;
}

const HELP_TEXT = `**Available Commands:**

• \`/help\` - Show this help message
• \`/think <message>\` - Show AI's reasoning process for this message
• \`/clear\` - Clear chat history

**Tips:**
• Use the 💭 toggle in the header to always show AI thoughts
• Type normally to chat with Symboliq
• The AI can help with code, analysis, and vision tasks`;

const ChatInput = ({ onSendMessage, isLoading, setIsLoading, showThoughts }: ChatInputProps) => {
    const [input, setInput] = useState('');

    const handleSubmit = async () => {
        if (!input.trim() || isLoading) return;

        const userMessage = input.trim();
        setInput('');

        // Parse commands
        if (userMessage.startsWith('/')) {
            const [command, ...args] = userMessage.split(' ');
            const commandArg = args.join(' ');

            switch (command.toLowerCase()) {
                case '/help':
                    onSendMessage('user', userMessage);
                    onSendMessage('system', HELP_TEXT);
                    return;

                case '/clear':
                    window.location.reload();
                    return;

                case '/think':
                    if (!commandArg) {
                        onSendMessage('user', userMessage);
                        onSendMessage('system', 'Usage: `/think <your message>` - Shows AI reasoning for your message');
                        return;
                    }
                    // Fall through to send with thoughts enabled
                    onSendMessage('user', `/think ${commandArg}`);
                    setIsLoading(true);
                    try {
                        const response = await sendMessage(commandArg, { showThoughts: true });
                        // Ensure result is a string
                        let aiContent: string;
                        if (response.result === null || response.result === undefined) {
                            aiContent = response.error || 'No response';
                        } else if (typeof response.result === 'string') {
                            aiContent = response.result;
                        } else {
                            aiContent = JSON.stringify(response.result, null, 2);
                        }
                        if (response.thought) {
                            aiContent = `💭 **Thinking:**\n${response.thought}\n\n**Response:**\n${aiContent}`;
                        }
                        onSendMessage('assistant', aiContent, undefined, { name: response.model_name, size: response.model_size });
                    } catch (error) {
                        console.error("Failed to send message", error);
                        onSendMessage('assistant', 'Sorry, I encountered an error. Please try again.');
                    } finally {
                        setIsLoading(false);
                    }
                    return;

                default:
                    onSendMessage('user', userMessage);
                    onSendMessage('system', `Unknown command: \`${command}\`. Type \`/help\` for available commands.`);
                    return;
            }
        }

        // Normal message
        onSendMessage('user', userMessage);

        setIsLoading(true);
        try {
            const response = await sendMessage(userMessage, { showThoughts });
            // Ensure result is a string
            let aiContent: string;
            if (response.result === null || response.result === undefined) {
                aiContent = response.error || 'No response';
            } else if (typeof response.result === 'string') {
                aiContent = response.result;
            } else {
                aiContent = JSON.stringify(response.result, null, 2);
            }

            const thought = showThoughts && response.thought ? response.thought : undefined;
            if (thought) {
                aiContent = `💭 **Thinking:**\n${thought}\n\n**Response:**\n${aiContent}`;
            }
            onSendMessage('assistant', aiContent, undefined, { name: response.model_name, size: response.model_size });
        } catch (error) {
            console.error("Failed to send message", error);
            onSendMessage('assistant', 'Sorry, I encountered an error. Please try again.');
        } finally {
            setIsLoading(false);
        }
    };

    const handleKeyDown = (e: React.KeyboardEvent) => {
        if (e.key === 'Enter' && !e.shiftKey) {
            e.preventDefault();
            handleSubmit();
        }
    };

    return (
        <div className="p-8 bg-gradient-to-t from-black via-black to-transparent">
            <div className="max-w-3xl mx-auto relative group">
                <input
                    type="text"
                    placeholder="Ask Symboliq... (try /help)"
                    className="w-full bg-[#0A0A0A] border border-neutral-800 text-white rounded-xl py-4 px-6 pr-12 focus:outline-none focus:border-white focus:ring-1 focus:ring-white/20 transition-all font-light placeholder:text-neutral-600 shadow-2xl disabled:opacity-50"
                    value={input}
                    onChange={(e) => setInput(e.target.value)}
                    onKeyDown={handleKeyDown}
                    disabled={isLoading}
                />
                <div className="absolute right-4 top-1/2 transform -translate-y-1/2 text-neutral-600 flex items-center gap-2">
                    <span className="text-xs border border-neutral-800 px-1.5 py-0.5 rounded font-mono">⏎</span>
                </div>
            </div>
            <div className="text-center mt-4">
                <p className="text-[10px] text-neutral-700 font-mono tracking-widest uppercase">
                    Running Locally • No Data Leaves This Device
                </p>
            </div>
        </div>
    );
};

export default ChatInput;
