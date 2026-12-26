
#include <stdio.h>
#include <stdlib.h>
#include <time.h>
#include <math.h>
#include <cuda_runtime.h>
#include <curand_kernel.h>

#define N 1024
#define D_MAX 30
#define M_MAX 10
#define L_MAX 5.0f
#define R 1.0f
#define P 500.0f
#define Q 500.0f

struct Agent {
    float p_con;
    float p_ext;
    float p_fat;
    float p_smo;
    float p_mov;
    int   t_inc;
    int   t_rec;
    int   status; // 0: susceptible, 1: infected/incubation, -1: quarantine, 2: recovered, -2: dead
    float x;
    float y;
};

__host__ __device__ float distance(float x1, float y1, float x2, float y2) {
    float dx = x1 - x2, dy = y1 - y2;
    return sqrtf(dx * dx + dy * dy);
}

float randomFloat(float min, float max) {
    return min + ((float)rand() / RAND_MAX) * (max - min);
}

void initializeAgents(struct Agent *agents, int numAgents) {
    for (int i = 0; i < numAgents; i++) {
        agents[i].p_con  = randomFloat(0.02f, 0.03f);
        agents[i].p_ext  = randomFloat(0.02f, 0.03f);
        agents[i].p_fat  = randomFloat(0.0f, 0.07f);
        agents[i].p_smo  = randomFloat(0.7f, 0.9f);
        agents[i].p_mov  = randomFloat(0.3f, 0.5f);
        agents[i].t_inc  = (randomFloat(0.0f, 1.0f) < 0.5f) ? 5 : 6;
        agents[i].t_rec  = 14;
        agents[i].status = 0;
        agents[i].x      = randomFloat(0.0f, P);
        agents[i].y      = randomFloat(0.0f, Q);
    }
}

void applyContagionRule(struct Agent *agents, int numAgents) {
    int *newStatus = (int*) malloc(numAgents * sizeof(int));
    for (int i = 0; i < numAgents; i++)
        newStatus[i] = agents[i].status;
    for (int i = 0; i < numAgents; i++) {
        if (agents[i].status == 0) {
            int exposed = 0;
            for (int j = 0; j < numAgents; j++) {
                if (i != j && agents[j].status > 0) {
                    if (distance(agents[i].x, agents[i].y, agents[j].x, agents[j].y) <= R) {
                        exposed = 1;
                        break;
                    }
                }
            }
            if (exposed && (randomFloat(0.0f, 1.0f) <= agents[i].p_con)) {
                newStatus[i] = 1;
                agents[i].t_inc = (randomFloat(0.0f, 1.0f) < 0.5f) ? 5 : 6;
                agents[i].t_rec = 14;
            }
        }
    }
    for (int i = 0; i < numAgents; i++)
        agents[i].status = newStatus[i];
    free(newStatus);
}

void applyMovementRule(struct Agent *agents, int numAgents) {
    for (int i = 0; i < numAgents; i++) {
        if (randomFloat(0.0f, 1.0f) <= agents[i].p_mov) {
            int delta = (randomFloat(0.0f, 1.0f) <= agents[i].p_smo) ? 1 : 0;
            float new_x, new_y;
            if (delta == 1) {
                new_x = agents[i].x + (2.0f * randomFloat(0.0f, 1.0f) - 1.0f) * L_MAX;
                new_y = agents[i].y + (2.0f * randomFloat(0.0f, 1.0f) - 1.0f) * L_MAX;
            } else {
                new_x = P * randomFloat(0.0f, 1.0f);
                new_y = Q * randomFloat(0.0f, 1.0f);
            }
            if (new_x < 0){
                new_x = 0;
            }
            if (new_x > P){
                new_x = P;
            }
            if (new_y < 0){
                new_y = 0;
            }
            if (new_y > Q){
                new_y = Q;
            }
            agents[i].x = new_x;
            agents[i].y = new_y;
        }
    }
}

void applyExternalContagionRule(struct Agent *agents, int numAgents) {
    for (int i = 0; i < numAgents; i++) {
        if (agents[i].status == 0) {
            if (randomFloat(0.0f, 1.0f) <= agents[i].p_ext) {
                agents[i].status = 1;
                agents[i].t_inc = (randomFloat(0.0f, 1.0f) < 0.5f) ? 5 : 6;
                agents[i].t_rec = 14;
            }
        }
    }
}

void updateInfectionProgress(struct Agent *agents, int numAgents) {
    for (int i = 0; i < numAgents; i++) {
        if (agents[i].status == 1) {
            if (agents[i].t_inc > 0) { agents[i].t_inc--; }
            if (agents[i].t_inc <= 0) { agents[i].status = -1; }
        } else if (agents[i].status == -1) {
            if (randomFloat(0.0f, 1.0f) <= agents[i].p_fat) {
                agents[i].status = -2;
            } else {
                if (agents[i].t_rec > 0) { agents[i].t_rec--; }
                if (agents[i].t_rec <= 0) { agents[i].status = 2; }
            }
        }
    }
}

void runCpu(struct Agent *agents) {
    int day, movement, i;
    int cumInfected[D_MAX] = {0}, cumRecovered[D_MAX] = {0}, cumFatal[D_MAX] = {0};
    int dailyInfected[D_MAX] = {0}, dailyRecovered[D_MAX] = {0}, dailyFatal[D_MAX] = {0};
    int prevInf = 0, prevRec = 0, prevFat = 0;

    for (i = 0; i < N; i++) {
        if (agents[i].status != 0) { prevInf++; }
        if (agents[i].status == 2) { prevRec++; }
        if (agents[i].status == -2) { prevFat++; }
    }

    for (day = 0; day < D_MAX; day++) {
        for (movement = 0; movement < M_MAX; movement++) {
            applyContagionRule(agents, N);
            applyMovementRule(agents, N);
        }
        applyExternalContagionRule(agents, N);
        updateInfectionProgress(agents, N);

        int currInf = 0, currRec = 0, currFat = 0;
        for (i = 0; i < N; i++) {
            if (agents[i].status != 0) { currInf++; }
            if (agents[i].status == 2) { currRec++; }
            if (agents[i].status == -2) { currFat++; }
        }
        cumInfected[day] = currInf;
        cumRecovered[day] = currRec;
        cumFatal[day] = currFat;
        dailyInfected[day] = currInf - prevInf;
        dailyRecovered[day] = currRec - prevRec;
        dailyFatal[day] = currFat - prevFat;
        prevInf = currInf; prevRec = currRec; prevFat = currFat;
    }

    printf("CPU sim results:\n");
    printf("End/Day\tNewInf\tCumInf\tNewRec\tCumRec\tNewFat\tCumFat\n");
    for (day = 0; day < D_MAX; day++) {
        printf("%d\t%d\t%d\t%d\t%d\t%d\t%d\n", day, dailyInfected[day], cumInfected[day],
               dailyRecovered[day], cumRecovered[day], dailyFatal[day], cumFatal[day]);
    }

    int firstInf = -1, halfInf = -1, fullInf = -1;
    int firstRec = -1, halfRec = -1, fullRec = -1;
    int firstFat = -1, halfFat = -1, fullFat = -1;
    for (day = 0; day < D_MAX; day++) {
        if (firstInf == -1 && dailyInfected[day] > 0) firstInf = day;
        if (halfInf == -1 && cumInfected[day] >= N/2) halfInf = day;
        if (fullInf == -1 && cumInfected[day] == N) fullInf = day;

        if (firstRec == -1 && dailyRecovered[day] > 0) firstRec = day;
        if (halfRec == -1 && cumRecovered[day] > 0 && cumRecovered[day] >= (cumRecovered[D_MAX-1] + 1)/2)
            halfRec = day;
        if (fullRec == -1 && cumRecovered[day] == cumRecovered[D_MAX-1])
            fullRec = day;

        if (firstFat == -1 && dailyFatal[day] > 0) firstFat = day;
        if (halfFat == -1 && cumFatal[day] > 0 && cumFatal[day] >= (cumFatal[D_MAX-1] + 1)/2)
            halfFat = day;
        if (fullFat == -1 && cumFatal[day] == cumFatal[D_MAX-1])
            fullFat = day;
    }

    printf("\nCPU\n");
    printf("First infection day %d\n", firstInf);
    if(halfInf != -1) {
        printf("Day when 50%% infected %d\n", halfInf);
    } else {
        printf("50%% infection not reached\n");
    }
    if(fullInf != -1) {
        printf("Day when 100%% infected %d\n", fullInf);
    } else {
        printf("100%% infection not reached\n");
    }
    printf("First recovery day %d\n", firstRec);
    if(halfRec != -1) {
        printf("Day when 50%% recovered %d\n", halfRec);
    } else {
        printf("50%% recovery not reached\n");
    }
    if(fullRec != -1) {
        printf("Day when all recoveries completed %d\n", fullRec);
    } else {
        printf("All recoveries not reached\n");
    }
    printf("First fatality day %d\n", firstFat);
    if(halfFat != -1) {
        printf("Day when 50%% fatalities recorded %d\n", halfFat);
    } else {
        printf("50%% fatality count not reached\n");
    }
    if(fullFat != -1) {
        printf("Day when al fatalities recorded %d\n", fullFat);
    } else {
        printf("All fatalities not reached\n");
    }
}

__device__ curandState globalStates[N];

__global__ void setupStates() {
    int id = threadIdx.x + blockDim.x * blockIdx.x;
    curand_init(clock64(), id, 0, &globalStates[id]);
}

__device__ float gpuRandom() {
    int id = threadIdx.x + blockDim.x * blockIdx.x;
    return curand_uniform(&globalStates[id]);
}

__global__ void contagionMovementRule(Agent *agents, int numAgents, int day, int move) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= numAgents) return;
    if (agents[i].status == 0) {
        int exposed = 0;
        for (int j = 0; j < numAgents; j++) {
            if (i != j && agents[j].status > 0) {
                if (distance(agents[i].x, agents[i].y, agents[j].x, agents[j].y) <= R) {
                    exposed = 1;
                    break;
                }
            }
        }
        if (exposed && (gpuRandom() <= agents[i].p_con)) {
            agents[i].status = 1;
            agents[i].t_inc = (gpuRandom() < 0.5f) ? 5 : 6;
            agents[i].t_rec = 14;
        }
    }
    if (gpuRandom() <= agents[i].p_mov) {
        int delta = (gpuRandom() <= agents[i].p_smo) ? 1 : 0;
        float new_x, new_y;
        if (delta == 1) {
            new_x = agents[i].x + (2.0f * gpuRandom() - 1.0f) * L_MAX;
            new_y = agents[i].y + (2.0f * gpuRandom() - 1.0f) * L_MAX;
        } else {
            new_x = P * gpuRandom();
            new_y = Q * gpuRandom();
        }
        if (new_x < 0){
            new_x = 0;
        }
        if (new_x > P){
            new_x = P;
        }
        if (new_y < 0){
            new_y = 0;
        }
        if (new_y > Q){
            new_y = Q;
        }
        agents[i].x = new_x;
        agents[i].y = new_y;
    }
}

__global__ void externalInfectionRule(Agent *agents, int numAgents, int day) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= numAgents) return;
    if (agents[i].status == 0) {
        if (gpuRandom() <= agents[i].p_ext) {
            agents[i].status = 1;
            agents[i].t_inc = (gpuRandom() < 0.5f) ? 5 : 6;
            agents[i].t_rec = 14;
        }
    }
}

__global__ void infectionProgressRule(Agent *agents, int numAgents, int day) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= numAgents) return;
    if (agents[i].status == 1) {
        if (agents[i].t_inc > 0) { agents[i].t_inc--; }
        if (agents[i].t_inc <= 0){ agents[i].status = -1; }
    } else if (agents[i].status == -1) {
        if (gpuRandom() <= agents[i].p_fat) {
            agents[i].status = -2;
        } else {
            if (agents[i].t_rec > 0){ agents[i].t_rec--; }
            if (agents[i].t_rec <= 0) { agents[i].status = 2; }
        }
    }
}

void runGpu(Agent *h_agents) {
    int day, movement, i;
    int blockSize = 256;
    int gridSize = (N + blockSize - 1) / blockSize;
    Agent *d_agents;
    cudaMalloc((void**)&d_agents, N * sizeof(Agent));
    cudaMemcpy(d_agents, h_agents, N * sizeof(Agent), cudaMemcpyHostToDevice);
    setupStates<<<gridSize, blockSize>>>();
    cudaDeviceSynchronize();  // Ensure all states are initialized
    int cumInfected[D_MAX] = {0}, cumRecovered[D_MAX] = {0}, cumFatal[D_MAX] = {0};
    int dailyInfected[D_MAX] = {0}, dailyRecovered[D_MAX] = {0}, dailyFatal[D_MAX] = {0};
    int prevInf = 0, prevRec = 0, prevFat = 0;

    for (i = 0; i < N; i++) {
        if (h_agents[i].status != 0) { prevInf++; }
        if (h_agents[i].status == 2) { prevRec++; }
        if (h_agents[i].status == -2) { prevFat++; }
    }

    for (day = 0; day < D_MAX; day++) {
        for (movement = 0; movement < M_MAX; movement++) {
            contagionMovementRule<<<gridSize, blockSize>>>(d_agents, N, day, movement);
            cudaDeviceSynchronize();
        }
        externalInfectionRule<<<gridSize, blockSize>>>(d_agents, N, day);
        cudaDeviceSynchronize();
        infectionProgressRule<<<gridSize, blockSize>>>(d_agents, N, day);
        cudaDeviceSynchronize();
        cudaMemcpy(h_agents, d_agents, N * sizeof(Agent), cudaMemcpyDeviceToHost);

        int currInf = 0, currRec = 0, currFat = 0;
        for (i = 0; i < N; i++) {
            if (h_agents[i].status != 0) { currInf++; }
            if (h_agents[i].status == 2) { currRec++; }
            if (h_agents[i].status == -2) { currFat++; }
        }
        cumInfected[day] = currInf;
        cumRecovered[day] = currRec;
        cumFatal[day] = currFat;
        dailyInfected[day] = currInf - prevInf;
        dailyRecovered[day] = currRec - prevRec;
        dailyFatal[day] = currFat - prevFat;
        prevInf = currInf; prevRec = currRec; prevFat = currFat;
    }

    printf("GPU sim results:\n");
    printf("End/day\tNewInf\tCumInf\tNewRec\tCumRec\tNewFat\tCumFat\n");
    for (day = 0; day < D_MAX; day++) {
        printf("%d\t%d\t%d\t%d\t%d\t%d\t%d\n", day, dailyInfected[day], cumInfected[day],
               dailyRecovered[day], cumRecovered[day], dailyFatal[day], cumFatal[day]);
    }

    int firstInf = -1, halfInf = -1, fullInf = -1;
    int firstRec = -1, halfRec = -1, fullRec = -1;
    int firstFat = -1, halfFat = -1, fullFat = -1;
    for (day = 0; day < D_MAX; day++) {
        if (firstInf == -1 && dailyInfected[day] > 0) { firstInf = day; }
        if (halfInf == -1 && cumInfected[day] >= N/2) { halfInf = day; }
        if (fullInf == -1 && cumInfected[day] == N) { fullInf = day; }
        if (firstRec == -1 && dailyRecovered[day] > 0) { firstRec = day; }
        if (halfRec == -1 && cumRecovered[day] > 0 && cumRecovered[day] >= (cumRecovered[D_MAX-1] + 1)/2) {
            halfRec = day;
        }
        if (fullRec == -1 && cumRecovered[day] == cumRecovered[D_MAX-1]) { fullRec = day; }
        if (firstFat == -1 && dailyFatal[day] > 0) { firstFat = day; }
        if (halfFat == -1 && cumFatal[day] > 0 && cumFatal[day] >= (cumFatal[D_MAX-1] + 1)/2) { halfFat = day; }
        if (fullFat == -1 && cumFatal[day] == cumFatal[D_MAX-1]) { fullFat = day; }
    }

    printf("\nGPU\n");
    printf("First infection day %d\n", firstInf);
    if(halfInf != -1) {
        printf("Day when 50%% infected %d\n", halfInf);
    } else {
        printf("50%% infection not reached\n");
    }
    if(fullInf != -1) {
        printf("Day when 100%% infected %d\n", fullInf);
    } else {
        printf("100%% infection not reahed\n");
    }
    printf("First recovery day %d\n", firstRec);
    if(halfRec != -1) {
        printf("Day when 50%% recovered %d\n", halfRec);
    } else {
        printf("50%% recovery not reached\n");
    }
    if(fullRec != -1) {
        printf("Day when all recoveries completed %d\n", fullRec);
    } else {
        printf("All recoveries not reached\n");
    }
    printf("First fatality day %d\n", firstFat);
    if(halfFat != -1) {
        printf("Day when 50%% fatalities recorded %d\n", halfFat);
    } else {
        printf("50%% fatality count not reached\n");
    }
    if(fullFat != -1) {
        printf("Day when all fatalities recorded %d\n", fullFat);
    } else {
        printf("All fatalities not reached\n");
    }

    cudaFree(d_agents);
}

int main() {
    srand(time(NULL));
    clock_t cpu_start = clock();
    Agent *agentsCPU = (Agent*) malloc(N * sizeof(Agent));
    Agent *agentsGPU = (Agent*) malloc(N * sizeof(Agent));
    initializeAgents(agentsCPU, N);
    for (int i = 0; i < N; i++)
        agentsGPU[i] = agentsCPU[i];
    runCpu(agentsCPU);
    clock_t cpu_end = clock();
    double cpuTime = ((double)(cpu_end - cpu_start)) / CLOCKS_PER_SEC;
    printf("\nCPU sim time %f seconds\n", cpuTime);

    cudaEvent_t start, stop;
    float gpuTime = 0.0f;
    cudaEventCreate(&start);
    cudaEventCreate(&stop);
    cudaEventRecord(start, 0);
    runGpu(agentsGPU);
    cudaEventRecord(stop, 0);
    cudaEventSynchronize(stop);
    cudaEventElapsedTime(&gpuTime, start, stop);
    printf("GPU sim time %f seconds\n", gpuTime / 1000.0f);

    free(agentsCPU);
    free(agentsGPU);
    return 0;
}
