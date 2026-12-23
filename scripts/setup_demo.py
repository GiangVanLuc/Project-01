from app.ml import train
from app.knowledge import KnowledgeEngine
from app.rl import ResponseBandit

if __name__ == '__main__':
    result = train()
    kb = KnowledgeEngine()
    bandit = ResponseBandit()
    print('MODEL:', result['test'])
    print('KB:', len(kb.docs), 'documents, graph:',kb.graph.number_of_nodes(),'nodes /',kb.graph.number_of_edges(),'edges')
    print('RL:', bandit.summary())
    print('Hoàn tất. Chạy: uvicorn app.main:app --reload')
