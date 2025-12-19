import { useState } from 'react';
import { sendMessage, sendMessageStream, learn, search, listTools, readFile, listDirectory } from '../services/api';

export interface Message {
    id: string;
    role: 'user' | 'assistant' | 'system';
    content: string;
    timestamp: Date;
    thought?: string;
    intent?: string;
}

interface ChatInputProps {
    onSendMessage: (role: 'user' | 'assistant' | 'system', content: string, thought?: string, modelInfo?: { name?: string; size?: number }) => void;
    onUpdateMessage?: (content: string) => void;  // For streaming updates
    isLoading: boolean;
    setIsLoading: (loading: boolean) => void;
    showThoughts: boolean;
    messages: Message[];
    onModelDetected?: (model: string, size: number | null) => void;
}

const HELP_TEXT = `**Available Commands:**

**Memory & Learning**
• \`/learn <text>\` - Teach the AI a new fact (saves to long-term memory)
• \`/search <query>\` - Search the knowledge base
• \`/stats\` - Show system statistics

**File Operations**
• \`/read <file_path>\` - Read and display file contents
• \`/list [directory]\` - List directory contents (default: current directory)

**System**
• \`/think <message>\` - Show AI's reasoning process for this message
• \`/tools\` - List all available MCP tools
• \`/clear\` - Clear chat history
• \`/help\` - Show this help message

**Tips:**
• Use the 💭 toggle in the header to always show AI thoughts
• Type normally to chat with Symboliq
• The AI can help with code, analysis, and vision tasks`;


const ChatInput = ({ onSendMessage, onUpdateMessage, onModelDetected, isLoading, setIsLoading, showThoughts, messages }: ChatInputProps) => {
    // Build history from messages for API calls (limited to last 5 for performance)
    const buildHistory = () => {
        return messages
            .filter(m => m.role === 'user' || m.role === 'assistant')
            .slice(-5)
            .map(m => ({ role: m.role, content: m.content }));
    };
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
                        const response = await sendMessage(commandArg, { showThoughts: true, history: buildHistory() });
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

                case '/learn':
                    if (!commandArg) {
                        onSendMessage('user', userMessage);
                        onSendMessage('system', 'Usage: `/learn <text>` - Teach the AI a new fact');
                        return;
                    }
                    onSendMessage('user', userMessage);
                    setIsLoading(true);
                    try {
                        const response = await learn(commandArg);
                        if (response.success) {
                            onSendMessage('system', `✓ Text learned successfully!\nDocument ID: ${response.doc_id}\nChunks: ${response.chunks}`);
                        } else {
                            onSendMessage('system', `Error: ${response.error}`);
                        }
                    } catch (error) {
                        console.error("Learn error:", error);
                        onSendMessage('system', 'Failed to learn text. Please try again.');
                    } finally {
                        setIsLoading(false);
                    }
                    return;

                case '/search':
                    if (!commandArg) {
                        onSendMessage('user', userMessage);
                        onSendMessage('system', 'Usage: `/search <query>` - Search the knowledge base');
                        return;
                    }
                    onSendMessage('user', userMessage);
                    setIsLoading(true);
                    try {
                        const response = await search(commandArg);
                        if (response.success && response.results.length > 0) {
                            let resultText = `**Found ${response.results.length} results:**\n\n`;
                            response.results.forEach((result, i) => {
                                const preview = result.text.length > 200 ? result.text.substring(0, 200) + '...' : result.text;
                                resultText += `**Result ${i + 1}** (score: ${result.score.toFixed(3)})\n${preview}\n\n`;
                            });
                            onSendMessage('system', resultText);
                        } else {
                            onSendMessage('system', 'No results found.');
                        }
                    } catch (error) {
                        console.error("Search error:", error);
                        onSendMessage('system', 'Failed to search. Please try again.');
                    } finally {
                        setIsLoading(false);
                    }
                    return;

                case '/stats':
                    onSendMessage('user', userMessage);
                    setIsLoading(true);
                    try {
                        const { getStats } = await import('../services/api');
                        const response = await getStats();
                        const kb = response.knowledge_base || {};
                        let statsText = '**System Statistics**\n\n';
                        statsText += `**Knowledge Base:**\n`;
                        statsText += `• Total vectors: ${kb.total_vectors || 0}\n`;
                        statsText += `• Dimension: ${kb.dimension || 0}\n`;
                        statsText += `• Index type: ${kb.index_type || 'N/A'}\n`;
                        onSendMessage('system', statsText);
                    } catch (error) {
                        console.error("Stats error:", error);
                        onSendMessage('system', 'Failed to get stats. Please try again.');
                    } finally {
                        setIsLoading(false);
                    }
                    return;

                case '/tools':
                    onSendMessage('user', userMessage);
                    setIsLoading(true);
                    try {
                        const response = await listTools();
                        if (response.success && response.tools.length > 0) {
                            let toolsText = `**Available MCP Tools (${response.tools.length}):**\n\n`;
                            response.tools.forEach(tool => {
                                const desc = tool.schema?.description || 'No description';
                                const shortDesc = desc.length > 60 ? desc.substring(0, 60) + '...' : desc;
                                toolsText += `• **${tool.name}**: ${shortDesc}\n`;
                            });
                            onSendMessage('system', toolsText);
                        } else {
                            onSendMessage('system', 'No tools available.');
                        }
                    } catch (error) {
                        console.error("Tools error:", error);
                        onSendMessage('system', 'Failed to list tools. Please try again.');
                    } finally {
                        setIsLoading(false);
                    }
                    return;

                case '/read':
                    if (!commandArg) {
                        onSendMessage('user', userMessage);
                        onSendMessage('system', 'Usage: `/read <file_path>` - Read and display file contents');
                        return;
                    }
                    onSendMessage('user', userMessage);
                    setIsLoading(true);
                    try {
                        const response = await readFile(commandArg);
                        if (response.success) {
                            const content = response.content.length > 2000
                                ? response.content.substring(0, 2000) + '\n... [truncated]'
                                : response.content;
                            onSendMessage('system', `**File: ${response.file_path}**\n\n\`\`\`\n${content}\n\`\`\``);
                        }
                    } catch (error) {
                        console.error("Read error:", error);
                        onSendMessage('system', `Failed to read file: ${commandArg}`);
                    } finally {
                        setIsLoading(false);
                    }
                    return;

                case '/list':
                    const dirPath = commandArg || '.';
                    onSendMessage('user', userMessage);
                    setIsLoading(true);
                    try {
                        const response = await listDirectory(dirPath);
                        if (response.success && response.items.length > 0) {
                            let listText = `**Directory: ${response.directory_path}** (${response.items.length} items)\n\n`;
                            response.items.sort((a, b) => {
                                if (a.is_dir && !b.is_dir) return -1;
                                if (!a.is_dir && b.is_dir) return 1;
                                return a.name.localeCompare(b.name);
                            }).forEach(item => {
                                if (item.is_dir) {
                                    listText += `📁 **${item.name}/**\n`;
                                } else {
                                    const size = item.size ? ` (${item.size.toLocaleString()} bytes)` : '';
                                    listText += `📄 ${item.name}${size}\n`;
                                }
                            });
                            onSendMessage('system', listText);
                        } else {
                            onSendMessage('system', 'Directory is empty.');
                        }
                    } catch (error) {
                        console.error("List error:", error);
                        onSendMessage('system', `Failed to list directory: ${dirPath}`);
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

        // Normal message - use streaming
        onSendMessage('user', userMessage);

        setIsLoading(true);
        let messageStarted = false;

        try {
            await sendMessageStream(
                userMessage,
                { showThoughts, history: buildHistory() },
                {
                    onToken: (accumulatedContent) => {
                        if (!messageStarted) {
                            // Add assistant message on first token
                            onSendMessage('assistant', accumulatedContent);
                            messageStarted = true;
                        } else {
                            // Update existing message
                            onUpdateMessage?.(accumulatedContent);
                        }
                    },
                    onInfo: (model, modelSize) => {
                        console.log(`Model info received: ${model}, size: ${modelSize}`);
                        if (onModelDetected) {
                            onModelDetected(model, modelSize);
                        }
                    },
                    onDone: (model, modelSize) => {
                        console.log(`Streaming complete, model: ${model}`);
                        if (onModelDetected) {
                            onModelDetected(model, modelSize);
                        }
                    },
                    onError: (error) => {
                        console.error("Streaming error:", error);
                        if (!messageStarted) {
                            onSendMessage('assistant', 'Sorry, I encountered an error. Please try again.');
                        } else {
                            onUpdateMessage?.('Sorry, I encountered an error. Please try again.');
                        }
                    }
                }
            );
        } catch (error) {
            console.error("Failed to send message", error);
            if (!messageStarted) {
                onSendMessage('assistant', 'Sorry, I encountered an error. Please try again.');
            }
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
        <div
            className="p-8"
            style={{
                background: `linear-gradient(to top, var(--bg-primary), var(--bg-primary), transparent)`
            }}
        >
            <div className="max-w-3xl mx-auto relative group">
                <input
                    type="text"
                    placeholder="Ask Symboliq... (try /help)"
                    className="w-full rounded-xl py-4 px-6 pr-12 focus:outline-none transition-all font-light shadow-2xl disabled:opacity-50"
                    style={{
                        backgroundColor: 'var(--bg-tertiary)',
                        border: '1px solid var(--border-color)',
                        color: 'var(--text-primary)',
                    }}
                    value={input}
                    onChange={(e) => setInput(e.target.value)}
                    onKeyDown={handleKeyDown}
                    disabled={isLoading}
                />
                <div
                    className="absolute right-4 top-1/2 transform -translate-y-1/2 flex items-center gap-2"
                    style={{ color: 'var(--text-muted)' }}
                >
                    <span
                        className="text-xs px-1.5 py-0.5 rounded font-mono"
                        style={{ border: '1px solid var(--border-color)' }}
                    >⏎</span>
                </div>
            </div>
            <div className="text-center mt-4">
                <p
                    className="text-[10px] font-mono tracking-widest uppercase"
                    style={{ color: 'var(--text-muted)' }}
                >
                    Running Locally • No Data Leaves This Device
                </p>
            </div>
        </div>
    );
};

export default ChatInput;
