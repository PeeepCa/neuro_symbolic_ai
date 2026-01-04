import { useEffect, useRef } from 'react';
import { Code, FileText, Cpu, User, Terminal, Bot } from 'lucide-react';
import type { Message } from '../App';
import { useTheme } from '../contexts/ThemeContext';

interface DashboardProps {
    messages: Message[];
    isLoading: boolean;
    onSendMessage?: (message: string) => void;
}

const AIAvatar = () => (
    <div
        className="w-8 h-8 rounded-full flex-shrink-0 flex items-center justify-center"
        style={{
            border: '1px solid var(--border-color)',
            backgroundColor: 'var(--bg-card)'
        }}
    >
        <Bot className="w-5 h-5" style={{ color: 'var(--text-primary)' }} />
    </div>
);

const WelcomeScreen = ({ onSendMessage }: { onSendMessage?: (message: string) => void }) => {
    const { theme } = useTheme();
    const isLight = theme === 'light';

    return (
        <div className="flex gap-6 animate-fade-in">
            <AIAvatar />
            <div className="space-y-2">
                <div className="flex items-center space-x-2">
                    <span className="text-sm font-medium" style={{ color: 'var(--text-primary)' }}>Symboliq</span>
                    <span className="text-[10px] font-mono" style={{ color: 'var(--text-muted)' }}>
                        {new Date().toLocaleTimeString([], { hour: '2-digit', minute: '2-digit' })}
                    </span>
                </div>
                <p className="leading-relaxed font-light" style={{ color: 'var(--text-secondary)' }}>
                    System initialized. Local environment detected.
                    Knowledge base ready.
                    <br /><br />
                    I am ready. Shall we begin with <span style={{ color: 'var(--text-primary)' }}>Code</span>, <span style={{ color: 'var(--text-primary)' }}>Analysis</span>, or <span style={{ color: 'var(--text-primary)' }}>Vision</span> tasks?
                    <br /><br />
                    <span style={{ color: 'var(--text-muted)' }}>
                        Type <code
                            className="px-1.5 py-0.5 rounded text-sm"
                            style={{ backgroundColor: 'var(--bg-card)', color: 'var(--text-primary)' }}
                        >/help</code> to see available commands.
                    </span>
                </p>

                <div className="grid grid-cols-3 gap-4 mt-4">
                    <div
                        className="p-4 rounded-lg cursor-pointer transition-all hover:scale-[1.02]"
                        style={{
                            border: '1px solid var(--border-color)',
                            backgroundColor: isLight ? 'var(--bg-card)' : 'rgba(23, 23, 23, 0.5)'
                        }}
                        onClick={() => onSendMessage?.("Create a Python function that implements a binary search algorithm with proper error handling and type hints. Include docstrings and unit tests.")}
                    >
                        <Code className="w-4 h-4 mb-2" style={{ color: 'var(--text-secondary)' }} />
                        <div className="text-sm" style={{ color: 'var(--text-primary)' }}>Code Generation</div>
                        <div className="text-[10px]" style={{ color: 'var(--text-muted)' }}>Qwen 2.5 Coder</div>
                    </div>
                    <div
                        className="p-4 rounded-lg cursor-pointer transition-all hover:scale-[1.02]"
                        style={{
                            border: '1px solid var(--border-color)',
                            backgroundColor: isLight ? 'var(--bg-card)' : 'rgba(23, 23, 23, 0.5)'
                        }}
                        onClick={() => onSendMessage?.("Read file 'README.md' and summarize it")}
                    >
                        <FileText className="w-4 h-4 mb-2" style={{ color: 'var(--text-secondary)' }} />
                        <div className="text-sm" style={{ color: 'var(--text-primary)' }}>Document Analysis</div>
                        <div className="text-[10px]" style={{ color: 'var(--text-muted)' }}>FAISS + RAG</div>
                    </div>
                    <div
                        className="p-4 rounded-lg cursor-pointer transition-all hover:scale-[1.02]"
                        style={{
                            border: '1px solid var(--border-color)',
                            backgroundColor: isLight ? 'var(--bg-card)' : 'rgba(23, 23, 23, 0.5)'
                        }}
                        onClick={() => onSendMessage?.("Given the premises: 'All humans are mortal' and 'Socrates is human', use logical reasoning to derive the conclusion and explain the symbolic reasoning process.")}
                    >
                        <Cpu className="w-4 h-4 mb-2" style={{ color: 'var(--text-secondary)' }} />
                        <div className="text-sm" style={{ color: 'var(--text-primary)' }}>System Logic</div>
                        <div className="text-[10px]" style={{ color: 'var(--text-muted)' }}>Symbolic Reasoning</div>
                    </div>
                </div>
            </div>
        </div>
    );
};

// Simple markdown-like rendering for bold and code
const renderContent = (content: string) => {
    // Safety check for null/undefined
    if (!content || typeof content !== 'string') {
        return String(content ?? '');
    }
    // Replace markdown images, **text** with bold and `code` with inline code
    const parts = content.split(/(!\[.*?\]\(.*?\)|\*\*[^*]+\*\*|`[^`]+`)/g);
    return parts.map((part, i) => {
        // Image: ![alt](url)
        const imageMatch = part.match(/!\[(.*?)\]\((.*?)\)/);
        if (imageMatch) {
            return (
                <div key={i} className="my-3">
                    <img
                        src={imageMatch[2]}
                        alt={imageMatch[1]}
                        className="rounded-lg shadow-md border border-[var(--border-color)]"
                        style={{ maxWidth: '100%', maxHeight: '400px', objectFit: 'contain' }}
                        onError={(e) => {
                            e.currentTarget.style.display = 'none';
                            // Show error text instead
                            const span = document.createElement('span');
                            span.innerText = `[Image: ${imageMatch[1]} (failed to load)]`;
                            span.style.color = 'var(--text-muted)';
                            span.style.fontSize = '0.8rem';
                            e.currentTarget.parentElement?.appendChild(span);
                        }}
                    />
                </div>
            );
        }
        if (part.startsWith('**') && part.endsWith('**')) {
            return <strong key={i} className="font-semibold" style={{ color: 'var(--text-primary)' }}>{part.slice(2, -2)}</strong>;
        }
        if (part.startsWith('`') && part.endsWith('`')) {
            return <code key={i} className="px-1.5 py-0.5 rounded text-sm font-mono" style={{ backgroundColor: 'var(--bg-hover)' }}>{part.slice(1, -1)}</code>;
        }
        return part;
    });
};

const ChatMessage = ({ message }: { message: Message }) => {
    const { theme } = useTheme();
    const isLight = theme === 'light';
    const isUser = message.role === 'user';
    const isSystem = message.role === 'system';

    if (isSystem) {
        return (
            <div className="flex gap-4">
                <div className="w-8 h-8 rounded-full border border-blue-500/30 flex items-center justify-center flex-shrink-0 bg-blue-950/30">
                    <Terminal className="w-4 h-4 text-blue-400" />
                </div>
                <div className="max-w-[80%]">
                    <div className="flex items-center space-x-2 mb-1">
                        <span className="text-sm font-medium text-blue-400">System</span>
                        <span className="text-[10px] font-mono" style={{ color: 'var(--text-muted)' }}>
                            {message.timestamp.toLocaleTimeString([], { hour: '2-digit', minute: '2-digit' })}
                        </span>
                    </div>
                    <div className="rounded-xl px-4 py-3 bg-blue-950/20 border border-blue-500/20" style={{ color: 'var(--text-secondary)' }}>
                        <div className="leading-relaxed font-light whitespace-pre-wrap">
                            {renderContent(message.content)}
                        </div>
                    </div>
                </div>
            </div>
        );
    }

    return (
        <div className={`flex gap-4 ${isUser ? 'justify-end' : ''}`}>
            {!isUser && (
                <AIAvatar />
            )}
            <div className={`max-w-[80%] ${isUser ? 'order-1' : ''}`}>
                <div className="flex items-center space-x-2 mb-1">
                    <span className="text-sm font-medium" style={{ color: 'var(--text-primary)' }}>
                        {isUser ? 'You' : 'Symboliq'}
                    </span>
                    <span className="text-[10px] font-mono" style={{ color: 'var(--text-muted)' }}>
                        {message.timestamp.toLocaleTimeString([], { hour: '2-digit', minute: '2-digit' })}
                    </span>
                </div>
                <div
                    className="rounded-xl px-4 py-3"
                    style={isUser
                        ? { backgroundColor: isLight ? '#171717' : '#ffffff', color: isLight ? '#ffffff' : '#000000' }
                        : { backgroundColor: 'var(--bg-card)', border: '1px solid var(--border-color)', color: 'var(--text-secondary)' }
                    }
                >
                    <div className="leading-relaxed font-light whitespace-pre-wrap">
                        {isUser ? message.content : renderContent(message.content)}
                    </div>
                </div>
            </div>
            {isUser && (
                <div
                    className="w-8 h-8 rounded-full flex items-center justify-center flex-shrink-0"
                    style={{ border: '1px solid var(--border-color)', backgroundColor: 'var(--bg-card)' }}
                >
                    <User className="w-4 h-4" style={{ color: 'var(--text-primary)' }} />
                </div>
            )}
        </div>
    );
};

const Dashboard = ({ messages, isLoading, onSendMessage }: DashboardProps) => {
    const scrollRef = useRef<HTMLDivElement>(null);

    // Auto-scroll to bottom when messages change or loading state changes
    useEffect(() => {
        if (scrollRef.current) {
            scrollRef.current.scrollTop = scrollRef.current.scrollHeight;
        }
    }, [messages, isLoading]);

    return (
        <div ref={scrollRef} className="flex-1 overflow-y-auto p-8 space-y-6 max-w-4xl mx-auto w-full">
            {messages.length === 0 ? (
                <WelcomeScreen onSendMessage={onSendMessage} />
            ) : (
                <>
                    {messages.map((message) => (
                        <ChatMessage key={message.id} message={message} />
                    ))}
                </>
            )}
        </div>
    );
};

export default Dashboard;

