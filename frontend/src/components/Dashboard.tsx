import { Bot, Code, FileText, Cpu } from 'lucide-react';

const Dashboard = () => {
    return (
        <div className="flex-1 overflow-y-auto p-8 space-y-12 max-w-4xl mx-auto w-full">
            <div className="flex gap-6 animate-fade-in">
                <div className="w-8 h-8 rounded-full border border-white/20 flex items-center justify-center flex-shrink-0 bg-black">
                    <Bot className="w-4 h-4 text-white" />
                </div>
                <div className="space-y-2">
                    <div className="flex items-center space-x-2">
                        <span className="text-sm font-medium text-white">Symboliq</span>
                        <span className="text-[10px] text-neutral-600 font-mono">08:42 AM</span>
                    </div>
                    <p className="text-neutral-300 leading-relaxed font-light">
                        System initialized. Local environment detected.
                        Knowledge base loaded with <span className="text-white border-b border-white/20">4,203 vectors</span>.
                        <br /><br />
                        I am ready. Shall we begin with <span className="text-white">Code</span>, <span className="text-white">Analysis</span>, or <span className="text-white">Vision</span> tasks?
                    </p>

                    <div className="grid grid-cols-3 gap-4 mt-4">
                        <div className="border border-neutral-800 p-4 rounded-lg hover:border-neutral-600 cursor-pointer transition-colors bg-neutral-900/20">
                            <Code className="w-4 h-4 mb-2 text-neutral-400" />
                            <div className="text-sm text-white">Code Generation</div>
                            <div className="text-[10px] text-neutral-500">Qwen 2.5 Coder</div>
                        </div>
                        <div className="border border-neutral-800 p-4 rounded-lg hover:border-neutral-600 cursor-pointer transition-colors bg-neutral-900/20">
                            <FileText className="w-4 h-4 mb-2 text-neutral-400" />
                            <div className="text-sm text-white">Document Analysis</div>
                            <div className="text-[10px] text-neutral-500">FAISS + RAG</div>
                        </div>
                        <div className="border border-neutral-800 p-4 rounded-lg hover:border-neutral-600 cursor-pointer transition-colors bg-neutral-900/20">
                            <Cpu className="w-4 h-4 mb-2 text-neutral-400" />
                            <div className="text-sm text-white">System Logic</div>
                            <div className="text-[10px] text-neutral-500">Symbolic Reasoning</div>
                        </div>
                    </div>
                </div>
            </div>
        </div>
    );
};

export default Dashboard;
