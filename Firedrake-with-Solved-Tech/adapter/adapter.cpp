#include "linglongamg.hpp"
#include <memory>
static thread_local string last_error;
extern "C" const char* fd_error(){return last_error.c_str();}
extern "C" void* fd_setup(int n,int nz,const int* ia,const int* ja,const double* a,const double* b,
                          const char* config,double* setup_ms){
    try{
        auto p=std::make_unique<LinglongAMG>(n,nz,ia,ja,a,b);
        *setup_ms=p->setup(config);
        return p.release();
    }catch(const std::exception& e){last_error=e.what();return nullptr;}
}
extern "C" int fd_solve(void* p,const double* b,double* x,double* ms,int* it){
    try{
        auto r=static_cast<LinglongAMG*>(p)->solve(b,x);
        if(!r.converged)throw std::runtime_error("linglongamg did not converge");
        *ms=r.ms;*it=r.it;return 0;
    }catch(const std::exception& e){last_error=e.what();return -1;}
}
extern "C" void fd_close(void* p){delete static_cast<LinglongAMG*>(p);}
