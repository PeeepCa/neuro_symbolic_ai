import { useEffect, useRef } from 'react';
import { Bot, Code, FileText, Cpu, User, Terminal } from 'lucide-react';
import type { Message } from '../App';

interface DashboardProps {
    messages: Message[];
    isLoading: boolean;
    onSendMessage?: (message: string) => void;
}

const WelcomeScreen = ({ onSendMessage }: { onSendMessage?: (message: string) => void }) => (
    <div className="flex gap-6 animate-fade-in">
        <div className="w-8 h-8 rounded-full border border-white/20 flex items-center justify-center flex-shrink-0 bg-black">
            <Bot className="w-4 h-4 text-white" />
        </div>
        <div className="space-y-2">
            <div className="flex items-center space-x-2">
                <span className="text-sm font-medium text-white">Symboliq</span>
                <span className="text-[10px] text-neutral-600 font-mono">
                    {new Date().toLocaleTimeString([], { hour: '2-digit', minute: '2-digit' })}
                </span>
            </div>
            <p className="text-neutral-300 leading-relaxed font-light">
                System initialized. Local environment detected.
                Knowledge base ready.
                <br /><br />
                I am ready. Shall we begin with <span className="text-white">Code</span>, <span className="text-white">Analysis</span>, or <span className="text-white">Vision</span> tasks?
                <br /><br />
                <span className="text-neutral-500">Type <code className="bg-neutral-900 px-1.5 py-0.5 rounded text-white">/help</code> to see available commands.</span>
            </p>

            <div className="grid grid-cols-3 gap-4 mt-4">
                <div
                    className="border border-neutral-800 p-4 rounded-lg hover:border-neutral-600 cursor-pointer transition-colors bg-neutral-900/20"
                    onClick={() => onSendMessage?.("Create a Python function that implements a binary search algorithm with proper error handling and type hints. Include docstrings and unit tests.")}
                >
                    <Code className="w-4 h-4 mb-2 text-neutral-400" />
                    <div className="text-sm text-white">Code Generation</div>
                    <div className="text-[10px] text-neutral-500">Qwen 2.5 Coder</div>
                </div>
                <div
                    className="border border-neutral-800 p-4 rounded-lg hover:border-neutral-600 cursor-pointer transition-colors bg-neutral-900/20"
                    onClick={() => onSendMessage?.("Analyze the uploaded document and provide a comprehensive summary highlighting the key points, main arguments, and any actionable insights.")}
                >
                    <FileText className="w-4 h-4 mb-2 text-neutral-400" />
                    <div className="text-sm text-white">Document Analysis</div>
                    <div className="text-[10px] text-neutral-500">FAISS + RAG</div>
                </div>
                <div
                    className="border border-neutral-800 p-4 rounded-lg hover:border-neutral-600 cursor-pointer transition-colors bg-neutral-900/20"
                    onClick={() => onSendMessage?.("Given the premises: 'All humans are mortal' and 'Socrates is human', use logical reasoning to derive the conclusion and explain the symbolic reasoning process.")}
                >
                    <Cpu className="w-4 h-4 mb-2 text-neutral-400" />
                    <div className="text-sm text-white">System Logic</div>
                    <div className="text-[10px] text-neutral-500">Symbolic Reasoning</div>
                </div>
            </div>
        </div>
    </div>
);

// Simple markdown-like rendering for bold and code
const renderContent = (content: string) => {
    // Safety check for null/undefined
    if (!content || typeof content !== 'string') {
        return String(content ?? '');
    }
    // Replace **text** with bold and `code` with inline code
    const parts = content.split(/(\*\*[^*]+\*\*|`[^`]+`)/g);
    return parts.map((part, i) => {
        if (part.startsWith('**') && part.endsWith('**')) {
            return <strong key={i} className="font-semibold text-white">{part.slice(2, -2)}</strong>;
        }
        if (part.startsWith('`') && part.endsWith('`')) {
            return <code key={i} className="bg-neutral-800 px-1.5 py-0.5 rounded text-sm font-mono">{part.slice(1, -1)}</code>;
        }
        return part;
    });
};

const ChatMessage = ({ message }: { message: Message }) => {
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
                        <span className="text-[10px] text-neutral-600 font-mono">
                            {message.timestamp.toLocaleTimeString([], { hour: '2-digit', minute: '2-digit' })}
                        </span>
                    </div>
                    <div className="rounded-xl px-4 py-3 bg-blue-950/20 text-neutral-300 border border-blue-500/20">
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
                <div className="w-8 h-8 rounded-full border border-white/20 flex items-center justify-center flex-shrink-0 bg-black">
                    <Bot className="w-4 h-4 text-white" />
                </div>
            )}
            <div className={`max-w-[80%] ${isUser ? 'order-1' : ''}`}>
                <div className="flex items-center space-x-2 mb-1">
                    <span className="text-sm font-medium text-white">
                        {isUser ? 'You' : 'Symboliq'}
                    </span>
                    <span className="text-[10px] text-neutral-600 font-mono">
                        {message.timestamp.toLocaleTimeString([], { hour: '2-digit', minute: '2-digit' })}
                    </span>
                </div>
                <div className={`rounded-xl px-4 py-3 ${isUser
                    ? 'bg-white text-black'
                    : 'bg-neutral-900 text-neutral-300 border border-neutral-800'
                    }`}>
                    <div className="leading-relaxed font-light whitespace-pre-wrap">
                        {isUser ? message.content : renderContent(message.content)}
                    </div>
                </div>
            </div>
            {isUser && (
                <div className="w-8 h-8 rounded-full border border-white/20 flex items-center justify-center flex-shrink-0 bg-neutral-900">
                    <User className="w-4 h-4 text-white" />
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
                    {isLoading && (
                        <div className="flex gap-4">
                            <div className="w-8 h-8 rounded-full border border-white/20 flex items-center justify-center flex-shrink-0 bg-black">
                                <Bot className="w-4 h-4 text-white animate-pulse" />
                            </div>
                            <div className="bg-neutral-900 rounded-xl px-4 py-3 border border-neutral-800">
                                <div className="flex space-x-1">
                                    <div className="w-2 h-2 bg-neutral-600 rounded-full animate-bounce" style={{ animationDelay: '0ms' }}></div>
                                    <div className="w-2 h-2 bg-neutral-600 rounded-full animate-bounce" style={{ animationDelay: '150ms' }}></div>
                                    <div className="w-2 h-2 bg-neutral-600 rounded-full animate-bounce" style={{ animationDelay: '300ms' }}></div>
                                </div>
                            </div>
                        </div>
                    )}
                </>
            )}
        </div>
    );
};

export default Dashboard;
