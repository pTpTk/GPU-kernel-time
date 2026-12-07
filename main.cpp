#include <vector>
#include <queue>
#include <cstdio>
#include <cassert>
#include <cstdlib>

constexpr int M = 64;
constexpr int N = 16384;
constexpr int K = 4096;
constexpr int BM = 64;
constexpr int BN = 256;
constexpr int BK = 64;
double BW = 18*1024; // 6000 Bytes per ns
double MEMORY_LATENCY_NS = 150; // 150ns each way
double THROUGHPUT_NS = BW * 512; // 2TFLOPS throughput
constexpr int SM_COUNT = 132;


enum class EventType
{
    ReadRequest,
    ReadResponse,
    WriteRequest,
    WriteResponse,
    ComputeRequest,
    ComputeResponse
};

struct Event
{
    double time;
    EventType type;
    int src_id;
    int dst_id;
    int size;
    int qid = 0;
};

struct EventCompare{
    bool operator()(const Event& l, const Event& r) const {
        return l.time > r.time;
    }
};

std::priority_queue<Event, std::vector<Event>, EventCompare> events;

class ThreadBlock
{
private:
    int id;
    int num_block_n;
    int num_block_m;
    int num_blocks_k;
    int block_k_iter_issue;
    int block_k_iter_complete;
    double timestamp;

    std::vector<int> full;
    std::vector<int> empty;

    void ComputeIssue(int size, int qid){
        assert(empty[qid] == 0);
        empty[qid] = 1;
        events.push({timestamp, EventType::ComputeRequest, id, id % SM_COUNT, size, qid});
    }
    
    void ReadIssue(int qid){
        assert(full[qid] == 0);
        full[qid] = 2;

        // load As
        events.push({timestamp, EventType::ReadRequest, id, 0, BM*BK, qid});
        // load Bs
        events.push({timestamp, EventType::ReadRequest, id, 0, BN*BK, qid});
        ++block_k_iter_issue;
    }

    void WriteIssue(){
        events.push({timestamp, EventType::WriteRequest, id, 0, BM*BN, 0});
    }
public:
    ThreadBlock(int id)
    : id(id),
      full (std::vector<int>(5, 0)),
      empty(std::vector<int>(5, 0))
    {
        num_block_n = id % (N / BN);
        num_block_m = id / (N / BN);
        num_blocks_k = K / BK;
        block_k_iter_issue = 0;
        block_k_iter_complete = 0;
        timestamp = 0;
    }

    void ReadHandle(Event e){
        timestamp = e.time;
        int qid = e.qid;
        assert(full[qid] == 2 || full[qid] == 1);
        --full[qid];

        if(full[qid] > 0) return;

        ComputeIssue(2*BM*BN*BK, qid);
    }

    void ComputeHandle(Event e){
        timestamp = e.time;
        int qid = e.qid;
        assert(empty[qid] == 1);
        --empty[qid];
        ++block_k_iter_complete;
        
        if(block_k_iter_issue < num_blocks_k){
            ReadIssue(qid);
        }

        if(block_k_iter_complete == num_blocks_k){
            WriteIssue();
        }
    }

    void Start(){
        ReadIssue(0);
        ReadIssue(1);
        ReadIssue(2);
        ReadIssue(3);
        ReadIssue(4);
    }
};

class Mem
{
private:
    double next_transfer_time = 0;

    void IssueTransfer(Event e) {
        const double start_time = std::max(e.time, next_transfer_time);
        const double transfer_time = e.size / BW;
        next_transfer_time = start_time + transfer_time;
        e.time = next_transfer_time;
        events.push(e);
    }
public:
    void Read(Event e){
        e.type = EventType::ReadResponse;
        e.dst_id = e.src_id;
        e.src_id = 0;
        IssueTransfer(e);
    }
    void Write(Event e){
        e.type = EventType::WriteResponse;
        e.dst_id = e.src_id;
        e.src_id = 0;
        IssueTransfer(e);
    }
};

class SM
{
private:
    int id;
    double next_compute_time = 0;
    double throughput = THROUGHPUT_NS / SM_COUNT;
public:
    SM(int id)
    : id(id) {}

    void Compute(Event e) {
        e.type = EventType::ComputeResponse;
        const double start_time = std::max(e.time, next_compute_time);
        const double compute_time = e.size / throughput;
        next_compute_time = start_time + compute_time;
        e.time = next_compute_time;
        e.dst_id = e.src_id;
        e.src_id = id;
        events.push(e);
    }
};


int main(int argc, char** argv){
    if(argc >= 2) BW = std::atof(argv[1]) * 1024;
    if(argc >= 3) MEMORY_LATENCY_NS = std::atof(argv[2]);

    const int num_blocks_m = M / BM;
    const int num_blocks_n = N / BN;
    const int num_blocks = num_blocks_m * num_blocks_n;

    std::vector<ThreadBlock> tb;
    for(int i = 0; i < num_blocks; ++i) {
        tb.emplace_back(i);
    }
    std::vector<SM> sm;
    for(int i = 0; i < SM_COUNT; ++i) {
        sm.emplace_back(i);
    }
    Mem memory;

    for(int i = 0; i < num_blocks; ++i) {
        tb[i].Start();
    }

    int completed_blocks = 0;
    double time = 0;

    // main loop
    while (completed_blocks < num_blocks && !events.empty()) {
        Event event = events.top();
        events.pop();

        switch(event.type){
            case EventType::ReadRequest:
                event.time += MEMORY_LATENCY_NS;
                memory.Read(event);
                break;
            case EventType::ReadResponse:
                event.time += MEMORY_LATENCY_NS;
                tb[event.dst_id].ReadHandle(event);
                break;
            case EventType::WriteRequest:
                event.time += MEMORY_LATENCY_NS;
                memory.Write(event);
                break;
            case EventType::WriteResponse:
                ++completed_blocks;
                break;
            case EventType::ComputeRequest:
                sm[event.dst_id].Compute(event);
                break;
            case EventType::ComputeResponse:
                tb[event.dst_id].ComputeHandle(event);
                break;
        }
        time = std::max(time, event.time);
    }

    printf("execution time: %.2f ns\n", time);
    printf("effective BW:   %.2f TB/s\n", (M*K+K*N+M*N) / time / 1024);

    return 0;
}