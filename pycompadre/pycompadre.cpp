#ifndef _GMLS_PYTHON_HPP_
#define _GMLS_PYTHON_HPP_

#include <nanobind/nanobind.h>
#include <vector>

NB_MAKE_OPAQUE(std::vector<int>);
NB_MAKE_OPAQUE(std::vector<double>);
NB_MAKE_OPAQUE(std::vector<size_t>);

#include <nanobind/ndarray.h>
#include <nanobind/stl/tuple.h>
#include <nanobind/eval.h>
#include <nanobind/stl/string.h>
#include <nanobind/stl/vector.h>

#include <Compadre_GMLS.hpp>
#include <Compadre_Evaluator.hpp>
#include <Compadre_PointCloudSearch.hpp>
#include <Compadre_KokkosParser.hpp>
#include <Compadre_Typedefs.hpp>
#include <Kokkos_Core.hpp>
#include <assert.h>
#include <memory>
#include <new>
#include <iostream>
#ifdef COMPADRE_USE_MPI
    #include <mpi.h>
#endif


//template< bool B, class T = void >
//using enable_if_t = typename std::enable_if<B,T>::type;

using namespace Compadre;
namespace nb = nanobind;


// row-major
template <size_t Rank, typename T>
inline bool is_c_contig(const nb::ndarray<nb::numpy, T> &a) {
    if (a.ndim() != (int) Rank)
        throw std::runtime_error("is_c_contig: rank mismatch.");

    bool ok = (a.stride((int)Rank - 1) == 1);
    for (int k = (int)Rank - 2; k >= 0; --k)
        ok &= (a.stride(k) == a.stride(k + 1) * (ssize_t) a.shape(k + 1));
    return ok;
}

// column-major
template <size_t Rank, typename T>
inline bool is_f_contig(const nb::ndarray<nb::numpy, T> &a) {
    if (a.ndim() != (int) Rank)
        throw std::runtime_error("is_f_contig: rank mismatch.");

    bool ok = (a.stride(0) == 1);
    for (size_t k = 1; k < Rank; ++k)
        ok &= (a.stride((int)k) == a.stride((int)k - 1) * (ssize_t) a.shape((int)k - 1));
    return ok;
}

// row-major
template <size_t Rank, typename T, typename... Ix>
inline const T& access_c_contig(const nb::ndarray<nb::numpy, T> &a, Ix... idx) {
    static_assert(sizeof...(Ix) == Rank, "access_c_contig: wrong number of indices.");
    static_assert((std::is_integral_v<Ix> && ...), "access_c_contig: indices must be integral.");

    if (a.ndim() != (int) Rank)
        throw std::runtime_error("access_c_contig: rank mismatch.");

    const ssize_t I[Rank] = { (ssize_t) idx... };

    ssize_t lin = I[0];
    for (size_t d = 1; d < Rank; ++d)
        lin = lin * (ssize_t) a.shape((int)d) + I[d];

    return ((const T*) a.data())[lin];
}

template <size_t Rank, typename T, typename... Ix>
inline T& access_c_contig(nb::ndarray<nb::numpy, T> &a, Ix... idx) {
    static_assert(sizeof...(Ix) == Rank, "access_c_contig: wrong number of indices.");
    static_assert((std::is_integral_v<Ix> && ...), "access_c_contig: indices must be integral.");

    if (a.ndim() != (int) Rank)
        throw std::runtime_error("access_c_contig: rank mismatch.");

    const ssize_t I[Rank] = { (ssize_t) idx... };

    ssize_t lin = I[0];
    for (size_t d = 1; d < Rank; ++d)
        lin = lin * (ssize_t) a.shape((int)d) + I[d];

    return ((T*) a.data())[lin];
}

// column-major
template <size_t Rank, typename T, typename... Ix>
inline const T& access_f_contig(const nb::ndarray<nb::numpy, T> &a, Ix... idx) {
    static_assert(sizeof...(Ix) == Rank, "access_f_contig: wrong number of indices.");
    static_assert((std::is_integral_v<Ix> && ...), "access_f_contig: indices must be integral.");

    if (a.ndim() != (int) Rank)
        throw std::runtime_error("access_f_contig: rank mismatch.");

    const ssize_t I[Rank] = { (ssize_t) idx... };

    // Column-major linearization: i0 + n0*(i1 + n1*(i2 + ...))
    ssize_t lin = I[Rank - 1];
    for (int d = (int)Rank - 2; d >= 0; --d)
        lin = lin * (ssize_t) a.shape(d) + I[d];

    return ((const T*) a.data())[lin];
}

template <size_t Rank, typename T, typename... Ix>
inline T& access_f_contig(nb::ndarray<nb::numpy, T> &a, Ix... idx) {
    static_assert(sizeof...(Ix) == Rank, "access_f_contig: wrong number of indices.");
    static_assert((std::is_integral_v<Ix> && ...), "access_f_contig: indices must be integral.");

    if (a.ndim() != (int) Rank)
        throw std::runtime_error("access_f_contig: rank mismatch.");

    const ssize_t I[Rank] = { (ssize_t) idx... };

    ssize_t lin = I[Rank - 1];
    for (int d = (int)Rank - 2; d >= 0; --d)
        lin = lin * (ssize_t) a.shape(d) + I[d];

    return ((T*) a.data())[lin];
}

// General strided accessor (C/F/sliced)
template <size_t Rank, typename T, typename... Ix>
inline const T& access_strided(const nb::ndarray<nb::numpy, T> &a, Ix... idx) {
    static_assert(sizeof...(Ix) == Rank, "access_strided: wrong number of indices.");
    static_assert((std::is_integral_v<Ix> && ...), "access_strided: indices must be integral.");

    if (a.ndim() != (int) Rank)
        throw std::runtime_error("access_strided: rank mismatch.");

    const ssize_t I[Rank] = { (ssize_t) idx... };

    ssize_t off = 0;
    for (size_t d = 0; d < Rank; ++d)
        off += I[d] * (ssize_t) a.stride((int)d);

    return ((const T*) a.data())[off];
}

template <size_t Rank, typename T, typename... Ix>
inline T& access_strided(nb::ndarray<nb::numpy, T> &a, Ix... idx) {
    static_assert(sizeof...(Ix) == Rank, "access_strided: wrong number of indices.");
    static_assert((std::is_integral_v<Ix> && ...), "access_strided: indices must be integral.");

    if (a.ndim() != (int) Rank)
        throw std::runtime_error("access_strided: rank mismatch.");

    const ssize_t I[Rank] = { (ssize_t) idx... };

    ssize_t off = 0;
    for (size_t d = 0; d < Rank; ++d)
        off += I[d] * (ssize_t) a.stride((int)d);

    return ((T*) a.data())[off];
}

template<typename T>
nb::ndarray<nb::numpy, T> create_new_array(const std::vector<size_t> dim_out) {
    size_t total_entries = 1;
    for (size_t i=0; i<dim_out.size(); ++i) {
        total_entries *= dim_out[i];
    }
    auto data_vec = new std::vector<T>(total_entries);
    std::fill(data_vec->begin(), data_vec->end(), 0.0);
    nb::capsule owner(data_vec, [](void *v) noexcept {
        delete static_cast<std::vector<T> *>(v);
    });
    return nb::ndarray<nb::numpy, T>(
        data_vec->data(),
        dim_out.size(),
        dim_out.data(),
        std::move(owner)
    );
}


// conversion of numpy arrays to kokkos arrays

template<typename space=Kokkos::HostSpace, typename T>
Kokkos::View<T*, space> convert_np_to_kokkos_1d(nb::ndarray<nb::numpy, T> array, 
        std::string new_label="convert_np_to_kokkos_1d array") {

    compadre_assert_release(array.ndim()==1 && "array must be of rank 1");

    Kokkos::View<T*, space> kokkos_array_device(new_label, array.shape(0));
    auto kokkos_array_host = Kokkos::create_mirror_view(kokkos_array_device);
    if (is_c_contig<1, T>(array) || is_f_contig<1, T>(array)) {
        Kokkos::parallel_for(Kokkos::RangePolicy<Kokkos::DefaultHostExecutionSpace>(0, array.shape(0)), [&](int i) {
            kokkos_array_host(i) = *(T*)((T*)array.data() + i);
        });
    } else {
        Kokkos::parallel_for(Kokkos::RangePolicy<Kokkos::DefaultHostExecutionSpace>(0, array.shape(0)), [&](int i) {
            kokkos_array_host(i) = access_strided<1, T>(array, i);
        });
    }
    Kokkos::fence();
    Kokkos::deep_copy(kokkos_array_device, kokkos_array_host);

    return kokkos_array_device;

}

template<typename space=Kokkos::HostSpace, typename layout=Kokkos::LayoutRight, typename T>
Kokkos::View<T**, layout, space> convert_np_to_kokkos_2d(nb::ndarray<nb::numpy, T> array,
        std::string new_label="convert_np_to_kokkos_2d array") {

    compadre_assert_release(array.ndim()==2 && "array must be of rank 2");

    Kokkos::View<T**, layout, space> kokkos_array_device(new_label, array.shape(0), array.shape(1));
    auto kokkos_array_host = Kokkos::create_mirror_view(kokkos_array_device);
    if (is_c_contig<2, T>(array)) {
        Kokkos::parallel_for(Kokkos::RangePolicy<Kokkos::DefaultHostExecutionSpace>(0, array.shape(0)), [&](int i) {
            for (size_t j=0; j<array.shape(1); ++j) {
                kokkos_array_host(i,j) = access_c_contig<2, T>(array, i, j);
            }
        });
    } else if (is_f_contig<2, T>(array)) {
        Kokkos::parallel_for(Kokkos::RangePolicy<Kokkos::DefaultHostExecutionSpace>(0, array.shape(0)), [&](int i) {
            for (size_t j=0; j<array.shape(1); ++j) {
                kokkos_array_host(i,j) = access_f_contig<2, T>(array, i, j);
            }
        });
    } else {
        Kokkos::parallel_for(Kokkos::RangePolicy<Kokkos::DefaultHostExecutionSpace>(0, array.shape(0)), [&](int i) {
            for (size_t j=0; j<array.shape(1); ++j) {
                kokkos_array_host(i,j) = access_strided<2, T>(array, i, j);
            }
        });
    }
    Kokkos::fence();
    Kokkos::deep_copy(kokkos_array_device, kokkos_array_host);

    return kokkos_array_device;

}

template<typename space=Kokkos::HostSpace, typename layout=Kokkos::LayoutRight, typename T>
Kokkos::View<T***, layout, space> convert_np_to_kokkos_3d(nb::ndarray<nb::numpy, T> array,
        std::string new_label="convert_np_to_kokkos_3d array") {

    compadre_assert_release(array.ndim()==3 && "array must be of rank 3");

    Kokkos::View<T***, layout, space> kokkos_array_device(new_label, array.shape(0), array.shape(1), array.shape(2));
    auto kokkos_array_host = Kokkos::create_mirror_view(kokkos_array_device);
    if (is_c_contig<3, T>(array)) {
        Kokkos::parallel_for(Kokkos::RangePolicy<Kokkos::DefaultHostExecutionSpace>(0, array.shape(0)), [&](int i) {
            for (size_t j=0; j<array.shape(1); ++j) {
                for (size_t k=0; k<array.shape(2); ++k) {
                    kokkos_array_host(i,j,k) = access_c_contig<3, T>(array, i, j, k);
                }
            }
        });
    } else if (is_f_contig<3, T>(array)) {
        Kokkos::parallel_for(Kokkos::RangePolicy<Kokkos::DefaultHostExecutionSpace>(0, array.shape(0)), [&](int i) {
            for (size_t j=0; j<array.shape(1); ++j) {
                for (size_t k=0; k<array.shape(2); ++k) {
                    kokkos_array_host(i,j,k) = access_f_contig<3, T>(array, i, j, k);
                }
            }
        });
    } else {
        Kokkos::parallel_for(Kokkos::RangePolicy<Kokkos::DefaultHostExecutionSpace>(0, array.shape(0)), [&](int i) {
            for (size_t j=0; j<array.shape(1); ++j) {
                for (size_t k=0; k<array.shape(2); ++k) {
                    kokkos_array_host(i,j,k) = access_strided<3, T>(array, i, j, k);
                }
            }
        });
    }
    Kokkos::fence();
    Kokkos::deep_copy(kokkos_array_device, kokkos_array_host);

    return kokkos_array_device;

}


// conversion of kokkos arrays to numpy arrays

template<typename T, typename T2=void>
struct cknp1d {
    nb::ndarray<nb::numpy, typename T::value_type> result;
    cknp1d (T kokkos_array_host) {

        auto dim_out_0 = kokkos_array_host.extent(0);
        std::vector<size_t> dim_out = {dim_out_0};
        result = create_new_array<typename T::value_type>(dim_out);
        typename T::value_type* data_ptr = (typename T::value_type*)result.data();
        Kokkos::parallel_for(Kokkos::RangePolicy<Kokkos::DefaultHostExecutionSpace>(0,dim_out_0), [&](int i) {
            data_ptr[i] = kokkos_array_host(i);
        });
        Kokkos::fence();

    }
    nb::ndarray<nb::numpy, typename T::value_type> convert() { return result; }
};

template<typename T>
struct cknp1d<T, Compadre::enable_if_t<(T::rank!=1)> > {
    nb::ndarray<nb::numpy, typename T::value_type> result;
    cknp1d (T kokkos_array_host) {
        std::vector<size_t> dim_out = {0};
        result = create_new_array<typename T::value_type>(dim_out);
    }
    nb::ndarray<nb::numpy, typename T::value_type> convert() { return result; }
};

template<typename T, typename T2=void>
struct cknp2d {
    nb::ndarray<nb::numpy, typename T::value_type> result;
    cknp2d (T kokkos_array_host) {

        size_t dim_out_0 = kokkos_array_host.extent(0);
        size_t dim_out_1 = kokkos_array_host.extent(1);

        std::vector<size_t> dim_out = {dim_out_0, dim_out_1};
        result = create_new_array<typename T::value_type>(dim_out);
        typename T::value_type* data_ptr = (typename T::value_type*)result.data();
        Kokkos::parallel_for(Kokkos::RangePolicy<Kokkos::DefaultHostExecutionSpace>(0,dim_out_0), [&](size_t i) {
            for (size_t j=0; j<dim_out_1; ++j) {
                data_ptr[i*dim_out_1 + j] = kokkos_array_host(i,j);
            }
        });
        Kokkos::fence();

    }
    nb::ndarray<nb::numpy, typename T::value_type> convert() { return result; }
};

template<typename T>
struct cknp2d<T, Compadre::enable_if_t<(T::rank!=2)> > {
    nb::ndarray<nb::numpy, typename T::value_type> result;
    cknp2d (T kokkos_array_host) {
        std::vector<size_t> dim_out = {0, 0};
        result = create_new_array<typename T::value_type>(dim_out);
    }
    nb::ndarray<nb::numpy, typename T::value_type> convert() { return result; }
};

template<typename T, typename T2=void>
struct cknp3d {
    nb::ndarray<nb::numpy, typename T::value_type> result;
    cknp3d (T kokkos_array_host) {

        auto dim_out_0 = kokkos_array_host.extent(0);
        auto dim_out_1 = kokkos_array_host.extent(1);
        auto dim_out_2 = kokkos_array_host.extent(2);

        std::vector<size_t> dim_out = {dim_out_0, dim_out_1, dim_out_2};
        result = create_new_array<typename T::value_type>(dim_out);
        typename T::value_type* data_ptr = (typename T::value_type*)result.data();
        Kokkos::parallel_for(Kokkos::RangePolicy<Kokkos::DefaultHostExecutionSpace>(0,dim_out_0), [&](int i) {
            for (int j=0; j<dim_out_1; ++j) {
                for (int k=0; k<dim_out_2; ++k) {
                    data_ptr[i*result.shape(1)*result.shape(2)+j*result.shape(2)+k] = kokkos_array_host(i,j,k);
                }
            }
        });
        Kokkos::fence();

    }
    nb::ndarray<nb::numpy, typename T::value_type, nb::ndim<3> > convert() { return result; }
};

template<typename T>
struct cknp3d<T, Compadre::enable_if_t<(T::rank!=3)> > {
    nb::ndarray<nb::numpy, typename T::value_type> result;
    cknp3d (T kokkos_array_host) {
        std::vector<size_t> dim_out = {0, 0, 0};
        result = create_new_array<typename T::value_type>(dim_out);
    }
    nb::ndarray<nb::numpy, typename T::value_type> convert() { return result; }
};


template<typename T>
nb::ndarray<nb::numpy, typename T::value_type> convert_kokkos_to_np(T kokkos_array_device) {

    // ensure data is accessible
    auto kokkos_array_host =
        Kokkos::create_mirror_view(kokkos_array_device);
    Kokkos::deep_copy(kokkos_array_host, kokkos_array_device);

    nb::ndarray<nb::numpy, typename T::value_type> result;
    if (T::rank==1) {
        result = cknp1d<decltype(kokkos_array_host)>(kokkos_array_host).convert();
    } else if (T::rank==2) {
        result = cknp2d<decltype(kokkos_array_host)>(kokkos_array_host).convert();
    } else if (T::rank==3) {
        result = cknp3d<decltype(kokkos_array_host)>(kokkos_array_host).convert();
    } else {
        compadre_assert_release(false && "Only (1 <= rank <= 3) supported.");
    }

    return result;

}


// Constructs a KokkosParser for Python (see KokkosParser): the Kokkos arguments always come from sys.orig_argv,
// the command line given to the Python executable, so args, if given, must be sys.argv or sys.orig_argv.
void initKokkosParserFromPython(KokkosParser* self, nb::handle args) {
    nb::module_ sys = nb::module_::import_("sys");
    nb::object argv = nb::getattr(sys, "argv", nb::none());
    nb::object orig_argv = nb::getattr(sys, "orig_argv", nb::list());
    if (!args.is_none()) {
        const bool is_command_line = args.is(argv) || args.is(orig_argv)
                || args.equal(argv) || args.equal(orig_argv);
        if (!is_command_line) {
            throw std::runtime_error("KokkosParser: args must be sys.argv or sys.orig_argv. Kokkos is always "
                    "initialized from sys.orig_argv, the command line given to the Python executable, so this "
                    "list would be ignored.");
        }
    }
    auto command_line = nb::cast<std::vector<std::string>>(orig_argv);
    if (command_line.empty() || Kokkos::is_initialized()) {
        // embedded in a C++ program (sys.orig_argv is empty), or Kokkos is running: as KokkosParser() in C++
        new (self) KokkosParser();
    } else {
        // run by the Python executable, and Kokkos is not initialized
        new (self) KokkosParser(command_line);
    }
}

// Quadrature as exposed to Python, holding the Kokkos runtime (see KokkosParser::runtime). The runtime is
// held by a first base class so it is released after Quadrature's Views; Quadrature itself is copied into
// device data, so it cannot hold a std::shared_ptr.
struct HoldsKokkosRuntime {
    std::shared_ptr<void> kokkos_runtime = KokkosParser::runtime();
};
struct PyQuadrature : HoldsKokkosRuntime, Quadrature {
    using Quadrature::Quadrature;
};

class ParticleHelper {
public:

    typedef Kokkos::View<double**, Kokkos::HostSpace> double_2d_view_type;
    typedef Kokkos::View<double*, Kokkos::HostSpace> double_1d_view_type;
    typedef Kokkos::View<int*, Kokkos::HostSpace> int_1d_view_type;
    typedef Kokkos::View<int*> int_1d_view_type_in_gmls;

private:

    // keeps a Kokkos runtime started by a KokkosParser running while this object owns Kokkos memory;
    // declared first, so it is released after every other member (see KokkosParser::runtime)
    std::shared_ptr<void> kokkos_runtime = KokkosParser::runtime();

    // gmls_object passed at instantiation 
    // or set after instantiation
    Compadre::GMLS* gmls_object;

    std::shared_ptr<Compadre::PointCloudSearch<double_2d_view_type> > point_cloud_search;

public:

    ParticleHelper() {

        gmls_object = nullptr;

    }

    // handles an lvalued argument (scope of GMLS is bound externally)
    ParticleHelper(GMLS* gmls_instance) : gmls_object(nullptr) {
        setGMLSObject(gmls_instance);
    }

    void setGMLSObject(GMLS* gmls_instance) {
        if (gmls_instance != gmls_object) {
            gmls_object = gmls_instance;
            // generateKDTree only called if new GMLS object provided
            this->generateKDTree();
        }
    }

    decltype(gmls_object) getGMLSObject() const {
        compadre_assert_release(gmls_object!=nullptr &&
                "getGMLSObject() called before setting the GMLS object");
        return gmls_object;
    }

    void setNeighbors(nb::ndarray<nb::numpy, local_index_type> input, bool verify_unisolvency = true) {

#ifdef COMPADRE_DEBUG
        if (input.ndim() != 2) {
            throw std::runtime_error("Number of dimensions must be two");
        }
#endif

        auto neighbor_lists = convert_np_to_kokkos_2d(input);
        
        // set values from Kokkos View
        compadre_assert_release(gmls_object!=nullptr &&
                "ParticleHelper used without an internal GMLS object set");
        gmls_object->setNeighborLists(neighbor_lists, verify_unisolvency);
    }

    GMLS::neighbor_lists_type getNeighborLists() {
        compadre_assert_release(gmls_object!=nullptr &&
                "ParticleHelper used without an internal GMLS object set");
        compadre_assert_release((gmls_object->getNeighborLists()->getNumberOfTargets()>0) && 
                "getNeighborLists() called, but neighbor lists were never set.");
        return *(gmls_object->getNeighborLists());
    }

    GMLS::neighbor_lists_type getAdditionalEvaluationIndices() {
        compadre_assert_release(gmls_object!=nullptr &&
                "ParticleHelper used without an internal GMLS object set");
        compadre_assert_release((gmls_object->getAdditionalEvaluationIndices()->getNumberOfTargets()>0) && 
                "getAdditionalEvaluationIndices() called, but additional evaluation indices were never set.");
        return *(gmls_object->getAdditionalEvaluationIndices());
    }

    nb::ndarray<nb::numpy, double> getSourceSites() {
        compadre_assert_release(gmls_object!=nullptr &&
                "ParticleHelper used without an internal GMLS object set");
        compadre_assert_release((gmls_object->getPointConnections()->_source_coordinates.extent(0)>0) && 
                "getSourceSites() called, but source sites were never set.");
        return convert_kokkos_to_np(gmls_object->getPointConnections()->_source_coordinates);
    }

    void setTargetSites(nb::ndarray<nb::numpy, double> input) {

        if (input.ndim() != 2) {
            throw std::runtime_error("Number of dimensions must be two");
        }

        compadre_assert_release(gmls_object!=nullptr &&
                "ParticleHelper used without an internal GMLS object set");
        if ((size_t)gmls_object->getGlobalDimensions()!=input.shape(1)) {
            throw std::runtime_error("Second dimension must be the same as GMLS spatial dimension");
        }

        auto target_coords = convert_np_to_kokkos_2d<device_memory_space>(input);
        
        // set values from Kokkos View
        gmls_object->setTargetSites(target_coords);
    }

    nb::ndarray<nb::numpy, double> getTargetSites() {
        compadre_assert_release(gmls_object!=nullptr &&
                "ParticleHelper used without an internal GMLS object set");
        compadre_assert_release((gmls_object->getPointConnections()->_target_coordinates.extent(0)>0) && 
                "getTargetSites() called, but target sites were never set.");
        return convert_kokkos_to_np(gmls_object->getPointConnections()->_target_coordinates);
    }

    void setWindowSizes(nb::ndarray<nb::numpy, double> input) {

        if (input.ndim() != 1) {
            throw std::runtime_error("Number of dimensions must be one");
        }
        
        auto epsilon = convert_np_to_kokkos_1d<device_memory_space>(input);
        
        compadre_assert_release(gmls_object!=nullptr &&
                "ParticleHelper used without an internal GMLS object set");
        // set values from Kokkos View
        gmls_object->setWindowSizes(epsilon);
    }
 
    nb::ndarray<nb::numpy, double> getWindowSizes() {
        compadre_assert_release(gmls_object!=nullptr &&
                "ParticleHelper used without an internal GMLS object set");
        if (gmls_object->getWindowSizes()->extent(0)<=0) {
            throw std::runtime_error("getWindowSizes() called, but window sizes were never set.");
        }
        return convert_kokkos_to_np(*gmls_object->getWindowSizes());
    }

    void setWindowSizesFromSourceSites(nb::ndarray<nb::numpy, double> input) {

        if (input.ndim() != 1) {
            throw std::runtime_error("Number of dimensions must be one");
        }
        
        auto epsilon = convert_np_to_kokkos_1d<device_memory_space>(input);
        
        compadre_assert_release(gmls_object!=nullptr &&
                "ParticleHelper used without an internal GMLS object set");
        // set values from Kokkos View
        gmls_object->setWindowSizesFromSourceSites(epsilon);
    }
 
    nb::ndarray<nb::numpy, double> getWindowSizesFromSourceSites() {
        compadre_assert_release(gmls_object!=nullptr &&
                "ParticleHelper used without an internal GMLS object set");
        if (gmls_object->getWindowSizesFromSourceSites()->extent(0)<=0) {
            throw std::runtime_error("getWindowSizesFromSourceSites() called, but window sizes from source sites were never set.");
        }
        return convert_kokkos_to_np(*gmls_object->getWindowSizesFromSourceSites());
    }

    void setTangentBundle(nb::ndarray<nb::numpy, double> input) {

        if (input.ndim() != 3) {
            throw std::runtime_error("Number of dimensions must be three");
        }

        compadre_assert_release(gmls_object!=nullptr &&
                "ParticleHelper used without an internal GMLS object set");
        if ((size_t)gmls_object->getGlobalDimensions()!=input.shape(1)) {
            throw std::runtime_error("Second dimension must be the same as GMLS spatial dimension");
        }

        if ((size_t)gmls_object->getGlobalDimensions()!=input.shape(2)) {
            throw std::runtime_error("Third dimension must be the same as GMLS spatial dimension");
        }
        
        auto device_tangent_bundle = convert_np_to_kokkos_3d<device_memory_space>(input);
        
        // set values from Kokkos View
        gmls_object->setTangentBundle(device_tangent_bundle);
    }

    nb::ndarray<nb::numpy, double> getTangentBundle() {
        compadre_assert_release(gmls_object!=nullptr &&
                "ParticleHelper used without an internal GMLS object set");
        compadre_assert_release((gmls_object->getTangentDirections()->extent(0)>0) && 
                "getTangentBundle() called, but tangent bundle was never set.");
        return convert_kokkos_to_np(*gmls_object->getTangentDirections());
    }

    void setReferenceOutwardNormalDirection(nb::ndarray<nb::numpy, double> input, bool use_to_orient_surface = true) {

        if (input.ndim() != 2) {
            throw std::runtime_error("Number of dimensions must be two");
        }

        compadre_assert_release(gmls_object!=nullptr &&
                "ParticleHelper used without an internal GMLS object set");
        if ((size_t)gmls_object->getGlobalDimensions()!=input.shape(1)) {
            throw std::runtime_error("Second dimension must be the same as GMLS spatial dimension");
        }
        
        auto device_reference_normal_directions = convert_np_to_kokkos_2d<device_memory_space>(input);
        
        // set values from Kokkos View
        gmls_object->setReferenceOutwardNormalDirection(device_reference_normal_directions, true /* use to orient surface*/);
    }

    nb::ndarray<nb::numpy, double> getReferenceOutwardNormalDirection() {
        compadre_assert_release(gmls_object!=nullptr &&
                "ParticleHelper used without an internal GMLS object set");
        compadre_assert_release((gmls_object->getReferenceNormalDirections()->extent(0)>0) && 
                "getReferenceNormalDirections() called, but normal directions were never set.");
        return convert_kokkos_to_np(*gmls_object->getReferenceNormalDirections());
    }

    void generateKDTree() {
        compadre_assert_release(gmls_object!=nullptr &&
                "ParticleHelper used without an internal GMLS object set");
        point_cloud_search = std::shared_ptr<Compadre::PointCloudSearch<double_2d_view_type> >(
                new Compadre::PointCloudSearch<double_2d_view_type>(
                    convert_np_to_kokkos_2d<host_memory_space>(
                        convert_kokkos_to_np(gmls_object->getPointConnections()->_source_coordinates)), 
                    gmls_object->getGlobalDimensions()
                )
        );
    }

    void generateKDTree(nb::ndarray<nb::numpy, double> input) {

        if (input.ndim() != 2) {
            throw std::runtime_error("Number of dimensions must be two");
        }

        compadre_assert_release(gmls_object!=nullptr &&
                "ParticleHelper used without an internal GMLS object set");
        if ((size_t)gmls_object->getGlobalDimensions()!=input.shape(1)) {
            throw std::runtime_error("Second dimension must be the same as GMLS spatial dimension");
        }

        auto source_coords = convert_np_to_kokkos_2d<device_memory_space>(input);
        
        // set values from Kokkos View
        gmls_object->setSourceSites(source_coords);
        this->generateKDTree();
    }

    void generateNeighborListsFromKNNSearchAndSet(nb::ndarray<nb::numpy, double> input, int poly_order, int dimension = 3, double epsilon_multiplier = 1.6, double max_search_radius = 0.0, bool scale_k_neighbor_radius = true, bool scale_num_neighbors = false, bool verify_unisolvency = true) {

#ifdef COMPADRE_DEBUG
        compadre_assert_release(gmls_object!=nullptr &&
                "ParticleHelper used without an internal GMLS object set");
#endif

        int neighbors_needed = Compadre::GMLS::getNP(poly_order, dimension, gmls_object->getReconstructionSpace());

#ifdef COMPADRE_DEBUG
        if (input.ndim() != 2) {
            throw std::runtime_error("Number of dimensions must be two");
        }

        if ((size_t)gmls_object->getGlobalDimensions()!=input.shape(1)) {
            throw std::runtime_error("Second dimension must be the same as GMLS spatial dimension");
        }
#endif
        
        auto target_coords = convert_np_to_kokkos_2d<host_memory_space>(input);
        gmls_object->setTargetSites(target_coords);

        // how many target sites
        int number_target_coords = target_coords.extent(0);

        // make empty neighbor list kokkos view
        int_1d_view_type neighbor_lists("neighbor lists", 0);
        
        // holds number of neighbors for each target
        int_1d_view_type number_of_neighbors_list("number of neighbors list", number_target_coords);
        
        // make epsilons kokkos view
        double_1d_view_type epsilon("h supports", number_target_coords);

        // call point_cloud_search using targets
        // use these neighbor lists and epsilons to set the gmls object
        compadre_assert_release(((int)scale_k_neighbor_radius + (int)scale_num_neighbors==1) && "One and only of scale kth neighbor's radius (scale_k_neighbor_radius) or scale number of neighbors (scale_num_neighbors) can be set true.");
        if (scale_num_neighbors) { 
            neighbors_needed = std::ceil(neighbors_needed*epsilon_multiplier);
            epsilon_multiplier = 1.0+1e-14;
        }

        size_t total_storage = point_cloud_search->generateCRNeighborListsFromKNNSearch(true /* is a dry run*/, target_coords, neighbor_lists, 
                number_of_neighbors_list, epsilon, neighbors_needed, epsilon_multiplier, max_search_radius, verify_unisolvency);

        Kokkos::resize(neighbor_lists, total_storage);
        Kokkos::fence();

        total_storage = point_cloud_search->generateCRNeighborListsFromKNNSearch(false /* not a dry run*/, target_coords, neighbor_lists, 
                number_of_neighbors_list, epsilon, neighbors_needed, epsilon_multiplier, max_search_radius, verify_unisolvency);
        Kokkos::fence();

        // set these views in the GMLS object
        gmls_object->setNeighborLists(neighbor_lists, number_of_neighbors_list);
        gmls_object->setWindowSizes(epsilon);

    }

    void generateNeighborListsFromSourceRadiusSearchAndSet(nb::ndarray<nb::numpy, double> input, 
            nb::ndarray<nb::numpy, double> source_window_sizes, int poly_order, int dimension = 3, 
            double max_search_radius = 0.0, bool verify_unisolvency = true) {

        compadre_assert_release(gmls_object!=nullptr &&
                "ParticleHelper used without an internal GMLS object set");
        compadre_assert_release(point_cloud_search!=nullptr &&
                "generateKDTree(source_sites) must be called before generateNeighborListsFromSourceRadiusSearchAndSet");

        if (input.ndim() != 2) {
            throw std::runtime_error("Number of dimensions of target_sites must be two");
        }
        if ((size_t)gmls_object->getGlobalDimensions()!=input.shape(1)) {
            throw std::runtime_error("Second dimension of target_sites must be the same as GMLS spatial dimension");
        }
        if (source_window_sizes.ndim() != 1) {
            throw std::runtime_error("Number of dimensions of source_window_sizes must be one");
        }
        if (gmls_object->getPointConnections()->_source_coordinates.extent(0)!=source_window_sizes.shape(0)) {
            throw std::runtime_error("source_window_sizes must have one entry per source site");
        }

        int neighbors_needed = Compadre::GMLS::getNP(poly_order, dimension, gmls_object->getReconstructionSpace());

        auto target_coords = convert_np_to_kokkos_2d<host_memory_space>(input);
        auto source_epsilons = convert_np_to_kokkos_1d<host_memory_space>(source_window_sizes);
        gmls_object->setTargetSites(target_coords);

        int number_target_coords = target_coords.extent(0);
        int_1d_view_type neighbor_lists("neighbor lists", 0);
        int_1d_view_type number_of_neighbors_list("number of neighbors list", number_target_coords);
        // window sizes for target sites (used for basis scaling)
        double_1d_view_type epsilon("h supports", number_target_coords);

        size_t total_storage = point_cloud_search->generateCRNeighborListsFromSourceRadiusSearch(true /* is a dry run*/, 
                target_coords, neighbor_lists, number_of_neighbors_list, epsilon, source_epsilons, 
                neighbors_needed, max_search_radius, verify_unisolvency);

        Kokkos::resize(neighbor_lists, total_storage);
        Kokkos::fence();

        point_cloud_search->generateCRNeighborListsFromSourceRadiusSearch(false /* not a dry run*/, 
                target_coords, neighbor_lists, number_of_neighbors_list, epsilon, source_epsilons, 
                neighbors_needed, max_search_radius, verify_unisolvency);
        Kokkos::fence();

        // set these views in the GMLS object
        gmls_object->setNeighborLists(neighbor_lists, number_of_neighbors_list, verify_unisolvency);
        gmls_object->setWindowSizes(epsilon);
        gmls_object->setWindowSizesFromSourceSites(source_epsilons);

    }
    
    void setAdditionalEvaluationSitesData(nb::ndarray<nb::numpy, local_index_type> input_indices, nb::ndarray<nb::numpy, double> input_coordinates) {

#ifdef COMPADRE_DEBUG
        if (input_indices.ndim() != 2) {
            throw std::runtime_error("Number of dimensions of input indices must be two");
        }
        if (input_coordinates.ndim() != 2) {
            throw std::runtime_error("Number of dimensions of input coordinates must be two");
        }
        compadre_assert_release(gmls_object!=nullptr &&
                "ParticleHelper used without an internal GMLS object set");
        if ((size_t)gmls_object->getGlobalDimensions()!=input_coordinates.shape(1)) {
            throw std::runtime_error("Second dimension of input coordinates must be the same as GMLS spatial dimension");
        }
#endif
        
        // overwrite existing data assuming a 2D layout
        auto neighbor_lists = convert_np_to_kokkos_2d(input_indices);
        // overwrite existing data assuming a 2D layout
        auto extra_coords = convert_np_to_kokkos_2d(input_coordinates);
    
        // set values from Kokkos View
        gmls_object->setAdditionalEvaluationSitesData(neighbor_lists, extra_coords);
    }

    nb::ndarray<nb::numpy, double> getPolynomialCoefficients(nb::ndarray<nb::numpy, double> input) {

        // create Kokkos View on host to copy into
        Kokkos::View<double**, Kokkos::HostSpace> source_data("source data", input.shape(0), (input.ndim()>1) ? input.shape(1) : 1); 

        if (input.ndim()==1) {
            // overwrite existing data assuming a 2D layout
            double* data_ptr = (double*)input.data();
            Kokkos::parallel_for(Kokkos::RangePolicy<Kokkos::DefaultHostExecutionSpace>(0, input.shape(0)), [=](int i) {
                source_data(i, 0) = data_ptr[i];
            });
        } else if (input.ndim()>1) {
            double* data_ptr = (double*)input.data();
            // overwrite existing data assuming a 2D layout
            Kokkos::parallel_for(Kokkos::RangePolicy<Kokkos::DefaultHostExecutionSpace>(0, input.shape(0)), [=](int i) {
                for (size_t j = 0; j < input.shape(1); ++j)
                {
                    source_data(i, j) = data_ptr[i*input.shape(1) + j];
                }
            });
        }
        Kokkos::fence();

        compadre_assert_release(gmls_object!=nullptr &&
                "ParticleHelper used without an internal GMLS object set");
        Compadre::Evaluator gmls_evaluator(gmls_object);
        auto polynomial_coefficients = gmls_evaluator.applyFullPolynomialCoefficientsBasisToDataAllComponents<double**, Kokkos::HostSpace>
            (source_data);

        auto dim_out_0 = polynomial_coefficients.extent(0);
        auto dim_out_1 = polynomial_coefficients.extent(1);

        std::vector<size_t> dim_out = {dim_out_0, dim_out_1};
        auto result = create_new_array<double>(dim_out);
        double* data_ptr = (double*)result.data();
        Kokkos::parallel_for(Kokkos::RangePolicy<Kokkos::DefaultHostExecutionSpace>(0, dim_out_0), [&](int i) {
            for (size_t j = 0; j < dim_out_1; ++j)
            {
                data_ptr[i*dim_out_1 + j] = polynomial_coefficients(i, j);
            }
        });
        Kokkos::fence();

        return result;
    }
 
    nb::ndarray<nb::numpy, double> applyStencil(const nb::ndarray<nb::numpy, double> input, const TargetOperation lro, const SamplingFunctional sro, const int evaluation_site_local_index = 0) const {
 
        // cast numpy data as Kokkos View
        host_unmanaged_matrix_right_type source_data((double *) input.data(), input.shape(0), (input.ndim()>1) ? input.shape(1) : 1);

        compadre_assert_release(gmls_object!=nullptr &&
                "ParticleHelper used without an internal GMLS object set");
        Compadre::Evaluator gmls_evaluator(gmls_object);
        if (lro==Compadre::TargetOperation::PartialYOfScalarPointEvaluation) {
            compadre_assert_release((gmls_object->getGlobalDimensions() > 1) && "Partial derivative w.r.t. y requested, but less than 2D problem.");
        } else if (lro==Compadre::TargetOperation::PartialZOfScalarPointEvaluation) {
            compadre_assert_release((gmls_object->getGlobalDimensions() > 2) && "Partial derivative w.r.t. z requested, but less than 3D problem.");
        }
        auto output_values = gmls_evaluator.applyAlphasToDataAllComponentsAllTargetSites<double**, Kokkos::HostSpace>
            (source_data, lro, sro, true /*scalar_as_vector_if_needed*/, evaluation_site_local_index);

        auto dim_out_0 = output_values.extent(0);
        auto dim_out_1 = output_values.extent(1);

        nb::ndarray<nb::numpy, double> result;

        if (dim_out_1>=2) {
            std::vector<size_t> dim_out = {dim_out_0, dim_out_1};
            result = create_new_array<double>(dim_out);
            Kokkos::parallel_for(Kokkos::RangePolicy<Kokkos::DefaultHostExecutionSpace>(0,dim_out_0), [&](int i) {
                for (size_t j=0; j<dim_out_1; ++j) {
                    *(double*)((double*)result.data() + i*dim_out_1 + j) = output_values(i,j);
                }
            });
            Kokkos::fence();
        }
        else if (dim_out_1==1) {
            std::vector<size_t> dim_out = {dim_out_0};
            result = create_new_array<double>(dim_out);
            Kokkos::parallel_for(Kokkos::RangePolicy<Kokkos::DefaultHostExecutionSpace>(0,dim_out_0), [&](int i) {
                *(double*)((double*)result.data() + i) = output_values(i,0);
            });
            Kokkos::fence();
        }

        return result;
    }
    
    nb::ndarray<nb::numpy, double> applyStencilAllTargetsAllAdditionalEvaluationSites(const nb::ndarray<nb::numpy, double> input, const TargetOperation lro, const SamplingFunctional sro) const {

        // cast numpy data as Kokkos View
        host_unmanaged_matrix_right_type source_data((double *) input.data(), input.shape(0), (input.ndim()>1) ? input.shape(1) : 1);

        compadre_assert_release(gmls_object!=nullptr &&
                "ParticleHelper used without an internal GMLS object set");
        Compadre::Evaluator gmls_evaluator(gmls_object);
        if (lro==Compadre::TargetOperation::PartialYOfScalarPointEvaluation) {
            compadre_assert_release((gmls_object->getGlobalDimensions() > 1) && "Partial derivative w.r.t. y requested, but less than 2D problem.");
        } else if (lro==Compadre::TargetOperation::PartialZOfScalarPointEvaluation) {
            compadre_assert_release((gmls_object->getGlobalDimensions() > 2) && "Partial derivative w.r.t. z requested, but less than 3D problem.");
        }
        // run one problem at extra site 0 (=target site) to get output size
        auto output_values = gmls_evaluator.applyAlphasToDataAllComponentsAllTargetSites<double**, Kokkos::HostSpace>
            (source_data, lro, sro, true /*scalar_as_vector_if_needed*/, 0);

        // get maximum number of additional sites plus target site (+1) per target site
        size_t max_additional_sites = gmls_object->getAdditionalEvaluationIndices()->getMaxNumNeighbors() + 1;
        gmls_object->getAdditionalEvaluationIndices()->computeMinNumNeighbors();

        // set dim_out_0 to 1 if setAdditionalEvaluationSitesData never called
        auto additional_evaluation_coords_size = gmls_object->getAdditionalPointConnections()->_source_coordinates.size();
        size_t dim_out_0 = (additional_evaluation_coords_size==0) ? 1 : max_additional_sites;
        auto dim_out_1 = output_values.extent(0);
        auto dim_out_2 = output_values.extent(1);

        nb::ndarray<nb::numpy, double> result;

        if (dim_out_2>=2) {
            std::vector<size_t> dim_out = {dim_out_0, dim_out_1, dim_out_2};
            result = create_new_array<double>(dim_out);
            for (size_t k=0; k<max_additional_sites; ++k) {
                if (k>0) {
                    output_values = gmls_evaluator.applyAlphasToDataAllComponentsAllTargetSites<double**, Kokkos::HostSpace>
                        (source_data, lro, sro, true /*scalar_as_vector_if_needed*/, k);
                }
                Kokkos::parallel_for(Kokkos::RangePolicy<Kokkos::DefaultHostExecutionSpace>(0,dim_out_1), [&](int i) {
                    for (size_t j=0; j<dim_out_2; ++j) {
                            //result(k,i,j) = output_values(i,j);
                            *(double*)((double*)result.data() + k*dim_out_1*dim_out_2 + i*dim_out_2 + j) = output_values(i,j);
                        }
                });
                Kokkos::fence();
            }
        }
        else if (dim_out_2==1) {
            std::vector<size_t> dim_out = {dim_out_0, dim_out_1};
            result = create_new_array<double>(dim_out);
            for (size_t k=0; k<max_additional_sites; ++k) {
                if (k>0) {
                    output_values = gmls_evaluator.applyAlphasToDataAllComponentsAllTargetSites<double**, Kokkos::HostSpace>
                        (source_data, lro, sro, true /*scalar_as_vector_if_needed*/, k);
                }
                Kokkos::parallel_for(Kokkos::RangePolicy<Kokkos::DefaultHostExecutionSpace>(0,dim_out_1), [&](int i) {
                    *(double*)((double*)result.data() + k*dim_out_1 + i) = output_values(i,0);
                });
                Kokkos::fence();
            }
        }

        return result;
    }

    double applyStencilSingleTarget(const nb::ndarray<nb::numpy, double> input, const TargetOperation lro, const SamplingFunctional sro, const int evaluation_site_local_index = 0) const {

        // cast numpy data as Kokkos View
        host_unmanaged_matrix_right_type source_data((double *) input.data(), input.shape(0), (input.ndim()>1) ? input.shape(1) : 1);

        compadre_assert_release(input.ndim()==1 && "Input given with dimensions > 1");

        compadre_assert_release(gmls_object!=nullptr &&
                "ParticleHelper used without an internal GMLS object set");
        Compadre::Evaluator gmls_evaluator(gmls_object);

        return gmls_evaluator.applyAlphasToDataSingleComponentSingleTargetSite(source_data, 0, lro, 0, evaluation_site_local_index, 0, 0, 0, 0, false);
    }
};

NB_MODULE(_pycompadre, m) {
    m.doc() = R"pbdoc(
PyCOMPADRE: Compadre Toolkit
-----------------------------

Important:
Be sure to initialize Kokkos before setting up any objects from this library,
by creating a KokkosParser object, i.e.:

.. code-block:: python

    kp = pycompadre.KokkosParser()

KokkosParser takes the Kokkos command-line arguments from sys.orig_argv (the
command line given to the Python executable), together with the KOKKOS_*
environment variables. If Kokkos is already initialized (by another
KokkosParser, or by a C++ program embedding Python), it joins the running
Kokkos. See KokkosParser for details.

Kokkos is finalized once `kp` (and any other KokkosParser) and every object
using Kokkos memory (GMLS, ParticleHelper, Quadrature) are gone, so these can
be released in any order.

GMLS type objects are passed to ParticleHelper objects, which refer to them,
so keep a GMLS object alive while a ParticleHelper uses it.

Project details at:
https://github.com/sandialabs/compadre

Implementation details at:
https://github.com/sandialabs/compadre/blob/master/pycompadre/pycompadre.cpp

)pbdoc";

    nb::class_<SamplingFunctional>(m, "SamplingFunctional")
    .def("__setstate__", [](nb::handle self, nb::tuple t) { // __setstate__
            if (t.size() != 6)
                throw std::runtime_error("Invalid state!");
            SamplingFunctional *sf = nb::inst_ptr<SamplingFunctional>(self);
            new (sf) SamplingFunctional(nb::cast<int>(t[0]), nb::cast<int>(t[1]), nb::cast<bool>(t[2]),
                                        nb::cast<bool>(t[3]), nb::cast<int>(t[4]), nb::cast<int>(t[5]));
            nb::inst_mark_ready(self);
        })
    .def("__getstate__", [](const SamplingFunctional &sf) { // __getstate__
            return nb::make_tuple(sf.input_rank, sf.output_rank, sf.use_target_site_weights,
                                  sf.nontrivial_nullspace, sf.transform_type, sf.id);
        });
    nb::dict sampling_functional;
    sampling_functional["PointSample"] = PointSample;
    sampling_functional["VectorPointSample"] = VectorPointSample;
    sampling_functional["ManifoldVectorPointSample"] = ManifoldVectorPointSample;
    sampling_functional["StaggeredEdgeAnalyticGradientIntegralSample"] = StaggeredEdgeAnalyticGradientIntegralSample;
    sampling_functional["StaggeredEdgeIntegralSample"] = StaggeredEdgeIntegralSample;
    sampling_functional["VaryingManifoldVectorPointSample"] = VaryingManifoldVectorPointSample;
    sampling_functional["FaceNormalIntegralSample"] = FaceNormalIntegralSample;
    sampling_functional["FaceNormalAverageSample"] = FaceNormalAverageSample;
    sampling_functional["EdgeTangentIntegralSample"] = EdgeTangentIntegralSample;
    sampling_functional["EdgeTangentAverageSample"] = EdgeTangentAverageSample;
    sampling_functional["CellAverageSample"] = CellAverageSample;
    sampling_functional["CellIntegralSample"] = CellIntegralSample;
    m.attr("SamplingFunctionals") = sampling_functional;

    nb::enum_<TargetOperation>(m, "TargetOperation")
    .value("ScalarPointEvaluation", TargetOperation::ScalarPointEvaluation)
    .value("VectorPointEvaluation", TargetOperation::VectorPointEvaluation)
    .value("LaplacianOfScalarPointEvaluation", TargetOperation::LaplacianOfScalarPointEvaluation)
    .value("VectorLaplacianPointEvaluation", TargetOperation::VectorLaplacianPointEvaluation)
    .value("GradientOfScalarPointEvaluation", TargetOperation::GradientOfScalarPointEvaluation)
    .value("GradientOfVectorPointEvaluation", TargetOperation::GradientOfVectorPointEvaluation)
    .value("DivergenceOfVectorPointEvaluation", TargetOperation::DivergenceOfVectorPointEvaluation)
    .value("CurlOfVectorPointEvaluation", TargetOperation::CurlOfVectorPointEvaluation)
    .value("CurlCurlOfVectorPointEvaluation", TargetOperation::CurlCurlOfVectorPointEvaluation)
    .value("PartialXOfScalarPointEvaluation", TargetOperation::PartialXOfScalarPointEvaluation)
    .value("PartialYOfScalarPointEvaluation", TargetOperation::PartialYOfScalarPointEvaluation)
    .value("PartialZOfScalarPointEvaluation", TargetOperation::PartialZOfScalarPointEvaluation)
    .value("ChainedStaggeredLaplacianOfScalarPointEvaluation", TargetOperation::ChainedStaggeredLaplacianOfScalarPointEvaluation)
    .value("GaussianCurvaturePointEvaluation", TargetOperation::GaussianCurvaturePointEvaluation)
    .value("CellAverageEvaluation", TargetOperation::CellAverageEvaluation)
    .value("CellIntegralEvaluation", TargetOperation::CellIntegralEvaluation)
    .value("FaceNormalAverageEvaluation", TargetOperation::FaceNormalAverageEvaluation)
    .value("FaceNormalIntegralEvaluation", TargetOperation::FaceNormalIntegralEvaluation)
    .value("EdgeTangentAverageEvaluation", TargetOperation::EdgeTangentAverageEvaluation)
    .value("EdgeTangentIntegralEvaluation", TargetOperation::EdgeTangentIntegralEvaluation)
    .export_values();


    nb::enum_<ReconstructionSpace>(m, "ReconstructionSpace")
    .value("ScalarTaylorPolynomial", ReconstructionSpace::ScalarTaylorPolynomial)
    .value("VectorTaylorPolynomial", ReconstructionSpace::VectorTaylorPolynomial)
    .value("VectorOfScalarClonesTaylorPolynomial", ReconstructionSpace::VectorOfScalarClonesTaylorPolynomial)
    .value("DivergenceFreeVectorTaylorPolynomial", ReconstructionSpace::DivergenceFreeVectorTaylorPolynomial)
    .value("BernsteinPolynomial", ReconstructionSpace::BernsteinPolynomial)
    .export_values();

    nb::enum_<WeightingFunctionType>(m, "WeightingFunctionType")
    .value("Power", WeightingFunctionType::Power)
    .value("Gaussian", WeightingFunctionType::Gaussian)
    .value("CubicSpline", WeightingFunctionType::CubicSpline)
    .value("CardinalCubicBSpline", WeightingFunctionType::CardinalCubicBSpline)
    .value("Cosine", WeightingFunctionType::Cosine)
    .value("Sigmoid", WeightingFunctionType::Sigmoid)
    .export_values();

    nb::enum_<DenseSolverType>(m, "DenseSolverType")
    .value("QR", DenseSolverType::QR)
    .value("CHOL", DenseSolverType::CHOL)
    .value("LU", DenseSolverType::CHOL)   // deprecated alias for CHOL
    .export_values();

    nb::enum_<ProblemType>(m, "ProblemType")
    .value("STANDARD", ProblemType::STANDARD)
    .value("MANIFOLD", ProblemType::MANIFOLD)
    .export_values();

    nb::enum_<ConstraintType>(m, "ConstraintType")
    .value("NO_CONSTRAINT", ConstraintType::NO_CONSTRAINT)
    .value("NEUMANN_GRAD_SCALAR", ConstraintType::NEUMANN_GRAD_SCALAR)
    .export_values();

    nb::enum_<QuadratureType>(m, "QuadratureType")
    .value("INVALID", QuadratureType::INVALID)
    .value("LINE", QuadratureType::LINE)
    .value("TRI", QuadratureType::TRI)
    .value("QUAD", QuadratureType::QUAD)
    .value("TET", QuadratureType::TET)
    .value("HEX", QuadratureType::HEX)
    .export_values();
    
    nb::class_<SolutionSet<host_memory_space> >(m, "SolutionSet", R"pbdoc(
        Class containing solution data from GMLS problems
    )pbdoc")
    .def("getAlpha", &SolutionSet<host_memory_space>::getAlpha<>, nb::arg("lro"), nb::arg("target_index"), nb::arg("output_component_axis_1"), nb::arg("output_component_axis_2"), nb::arg("neighbor_index"), nb::arg("input_component_axis_1"), nb::arg("input_component_axis_2"), nb::arg("additional_evaluation_site")=0);

    // helper functions
    nb::class_<ParticleHelper>(m, "ParticleHelper", R"pbdoc(
        Class to manage calling PointCloudSearch, moving data to/from Numpy arrays in Kokkos::Views,
        and applying GMLS solutions to multidimensional data arrays 
    )pbdoc")
    .def(nb::init<>(), R"pbdoc(
        Requires follow-on call to setGMLSObject(gmls_obj) before use
    )pbdoc")
    .def(nb::init<GMLS*>(), nb::arg("gmls_instance"))
    .def("generateKDTree", static_cast<void (ParticleHelper::*)(nb::ndarray<nb::numpy, double>)>(&ParticleHelper::generateKDTree))
    .def("generateNeighborListsFromKNNSearchAndSet", &ParticleHelper::generateNeighborListsFromKNNSearchAndSet,
            nb::arg("target_sites"), nb::arg("poly_order"), nb::arg("dimension") = 3, nb::arg("epsilon_multiplier") = 1.6, 
            nb::arg("max_search_radius") = 0.0, nb::arg("scale_k_neighbor_radius") = true, 
            nb::arg("scale_num_neighbors") = false, nb::arg("verify_unisolvency") = true)
    .def("generateNeighborListsFromSourceRadiusSearchAndSet", &ParticleHelper::generateNeighborListsFromSourceRadiusSearchAndSet, 
            nb::arg("target_sites"), nb::arg("source_window_sizes"), nb::arg("poly_order"), nb::arg("dimension") = 3, 
            nb::arg("max_search_radius") = 0.0, nb::arg("verify_unisolvency") = true, R"pbdoc(
        Neighbor search where each source site has its own support (window size): source site s is a neighbor of
        target site t iff |x_t - x_s| < source_window_sizes[s]. Sets target sites, neighbor lists, target window sizes
        (distance to farthest neighbor, used for basis scaling), and window sizes from source sites (used in the kernel).
        Requires a prior call to generateKDTree(source_sites). With verify_unisolvency (default), raises if a target
        has fewer neighbors than unknowns.
    )pbdoc")
    .def("setNeighbors", &ParticleHelper::setNeighbors, nb::arg("neighbor_lists"), nb::arg("verify_unisolvency") = true,
            "Sets neighbor lists from 2D array where first column is number of neighbors for corresponding row's target site. "
            "With verify_unisolvency (default), raises if a target has fewer samples than unknowns.")
    .def("setGMLSObject", &ParticleHelper::setGMLSObject, nb::arg("gmls_object"))
    .def("getGMLSObject", &ParticleHelper::getGMLSObject, nb::rv_policy::reference_internal)
    .def("getAdditionalEvaluationIndices", &ParticleHelper::getAdditionalEvaluationIndices, nb::rv_policy::reference_internal)
    .def("getNeighborLists", &ParticleHelper::getNeighborLists, nb::rv_policy::reference_internal)
    .def("setWindowSizes", &ParticleHelper::setWindowSizes, nb::arg("window_sizes"))
    .def("getWindowSizes", &ParticleHelper::getWindowSizes)
    .def("setWindowSizesFromSourceSites", &ParticleHelper::setWindowSizesFromSourceSites, nb::arg("window_sizes"),
            "Sets window sizes for each source site, used in the weighting kernel instead of the target window sizes.")
    .def("getWindowSizesFromSourceSites", &ParticleHelper::getWindowSizesFromSourceSites)
    .def("getSourceSites", &ParticleHelper::getSourceSites)
    .def("setTargetSites", &ParticleHelper::setTargetSites, nb::arg("target_coordinates"))
    .def("getTargetSites", &ParticleHelper::getTargetSites)
    .def("setTangentBundle", &ParticleHelper::setTangentBundle, nb::arg("tangent_bundle"))
    .def("getTangentBundle", &ParticleHelper::getTangentBundle)
    .def("setReferenceOutwardNormalDirection", &ParticleHelper::setReferenceOutwardNormalDirection, nb::arg("reference_normal_directions"), nb::arg("use_to_orient_surface") = true)
    .def("getReferenceOutwardNormalDirection", &ParticleHelper::getReferenceOutwardNormalDirection)
    .def("setAdditionalEvaluationSitesData", &ParticleHelper::setAdditionalEvaluationSitesData, nb::arg("additional_evaluation_sites_neighbor_lists"), nb::arg("additional_evaluation_sites_coordinates"))
    .def("getPolynomialCoefficients", &ParticleHelper::getPolynomialCoefficients, nb::arg("input_data"))
    .def("applyStencilSingleTarget", &ParticleHelper::applyStencilSingleTarget, nb::arg("input_data"), nb::arg("target_operation")=TargetOperation::ScalarPointEvaluation, nb::arg("sampling_functional")=PointSample, nb::arg("evaluation_site_local_index")=0)
    .def("applyStencilAllTargetsAllAdditionalEvaluationSites", &ParticleHelper::applyStencilAllTargetsAllAdditionalEvaluationSites, nb::arg("input_data"), nb::arg("target_operation")=TargetOperation::ScalarPointEvaluation, nb::arg("sampling_functional")=PointSample)
    .def("applyStencil", &ParticleHelper::applyStencil, nb::arg("input_data"), nb::arg("target_operation")=TargetOperation::ScalarPointEvaluation, nb::arg("sampling_functional")=PointSample, nb::arg("evaluation_site_local_index")=0)
    .def("__setstate__", [](nb::handle self, nb::tuple t) { // __setstate__
            if (t.size() != 0)
                throw std::runtime_error("Invalid state!");
            ParticleHelper *ph = nb::inst_ptr<ParticleHelper>(self);
            new (ph) ParticleHelper();

            nb::inst_mark_ready(self);
        })
    .def("__getstate__", [](const ParticleHelper &ph) { // __getstate__
            return nb::make_tuple();
        });

    nb::class_<GMLS>(m, "GMLS")
    .def(nb::init<int,int,std::string,std::string,std::string,int>(),
            nb::arg("poly_order"),nb::arg("dimension")=3,nb::arg("dense_solver_type")="QR", 
            nb::arg("problem_type")="STANDARD", nb::arg("constraint_type")="NO_CONSTRAINT", 
            nb::arg("curvature_poly_order")=2)
    .def(nb::init<ReconstructionSpace,SamplingFunctional,int,int,std::string,std::string,std::string,int>(),
            nb::arg("reconstruction_space"),nb::arg("sampling_functional"),
            nb::arg("poly_order"),nb::arg("dimension")=3,nb::arg("dense_solver_type")="QR", 
            nb::arg("problem_type")="STANDARD", nb::arg("constraint_type")="NO_CONSTRAINT", 
            nb::arg("curvature_poly_order")=2)
    .def(nb::init<ReconstructionSpace,SamplingFunctional,SamplingFunctional,int,int,std::string,std::string,std::string,int>(),
            nb::arg("reconstruction_space"),nb::arg("polynomial_sampling_functional"),nb::arg("data_sampling_functional"),
            nb::arg("poly_order"),nb::arg("dimension")=3,nb::arg("dense_solver_type")="QR", 
            nb::arg("problem_type")="STANDARD", nb::arg("constraint_type")="NO_CONSTRAINT", 
            nb::arg("curvature_poly_order")=2)
    .def("getWeightingParameter", &GMLS::getWeightingParameter, nb::arg("parameter index")=0, "Get weighting kernel parameter[index].")
    .def("setWeightingParameter", &GMLS::setWeightingParameter, nb::arg("parameter value"), nb::arg("parameter index")=0, "Set weighting kernel parameter[index] to parameter value.")
    .def("setWeightingPower", &GMLS::setWeightingParameter, nb::arg("parameter value"), nb::arg("parameter index")=0, "Set weighting kernel parameter[index] to parameter value. [DEPRECATED]")
    .def("getWeightingType", &GMLS::getWeightingType, "Get the weighting type.")
    .def("setWeightingType", static_cast<void (GMLS::*)(const std::string&)>(&GMLS::setWeightingType), "Set the weighting type with a string.")
    .def("setWeightingType", static_cast<void (GMLS::*)(WeightingFunctionType)>(&GMLS::setWeightingType), "Set the weighting type with a WeightingFunctionType.")
    .def("setOrderOfQuadraturePoints", &GMLS::setOrderOfQuadraturePoints, nb::arg("order"))
    .def("setDimensionOfQuadraturePoints", &GMLS::setDimensionOfQuadraturePoints, nb::arg("dim"))
    .def("setQuadratureType", &GMLS::setQuadratureType, nb::arg("quadrature_type"))
    .def("addTargets", static_cast<void (GMLS::*)(TargetOperation)>(&GMLS::addTargets), "Add a target operation.")
    .def("addTargets", static_cast<void (GMLS::*)(std::vector<TargetOperation>)>(&GMLS::addTargets), "Add a list of target operations.")
    .def("generateAlphas", &GMLS::generateAlphas, nb::arg("number_of_batches")=1, nb::arg("keep_coefficients")=false, nb::arg("clear_cache")=true)
    .def("containsValidAlphas", &GMLS::containsValidAlphas)
    .def("getSolutionSet", &GMLS::getSolutionSetHost, nb::arg("validity_check")=true, nb::rv_policy::reference_internal)
    .def("getNP", &GMLS::getNP, "Get size of basis.")
    .def("getNN", &GMLS::getNN, "Heuristic number of neighbors.")
    .def("setTargetExtraData", [] (GMLS* gmls, nb::ndarray<nb::numpy, double> extra_data) {
        if (extra_data.ndim() != 2) {
            throw std::runtime_error("Number of dimensions must be two");
        }
        gmls->setTargetExtraData(convert_np_to_kokkos_2d(extra_data));
    })
    .def("setSourceExtraData", [] (GMLS* gmls, nb::ndarray<nb::numpy, double> extra_data) {
        if (extra_data.ndim() != 2) {
            throw std::runtime_error("Number of dimensions must be two");
        }
        gmls->setSourceExtraData(convert_np_to_kokkos_2d(extra_data));
    })
    .def("__setstate__", [](nb::handle self, nb::tuple t) { // __setstate__
            // 24 entries: states pickled before window sizes from source sites were supported
            if (t.size() != 24 && t.size() != 25)
                throw std::runtime_error("Invalid state!");

            GMLS *gmls = nb::inst_ptr<GMLS>(self);

            new (gmls) GMLS(nb::cast<const ReconstructionSpace>(t[0]),
                            nb::cast<const SamplingFunctional>(t[1]),
                            nb::cast<const SamplingFunctional>(t[2]),
                            nb::cast<const int>(t[3]),
                            nb::cast<const int>(t[4]),
                            nb::cast<const DenseSolverType>(t[5]),
                            nb::cast<const ProblemType>(t[6]),
                            nb::cast<const ConstraintType>(t[7]),
                            nb::cast<const int>(t[8]));

            gmls->setWeightingType(nb::cast<WeightingFunctionType>(t[9]));
            gmls->setWeightingParameter(nb::cast<int>(t[10]), 0);
            gmls->setWeightingParameter(nb::cast<int>(t[11]), 1);
            
            gmls->setCurvatureWeightingType(nb::cast<WeightingFunctionType>(t[12]));
            gmls->setCurvatureWeightingParameter(nb::cast<int>(t[13]), 0);
            gmls->setCurvatureWeightingParameter(nb::cast<int>(t[14]), 1);
            
            auto lro_list = nb::cast<nb::list>(t[15]);
            for (nb::handle obj_i : lro_list) {
                gmls->addTargets(nb::cast<TargetOperation>(obj_i));
            }
            
            // need to convert from numpy back to kokkos before setting problem data
            auto ss      = nb::cast<nb::ndarray<nb::numpy, double> >(t[16]);
            auto k_ss    = convert_np_to_kokkos_2d(ss);
            auto ts      = nb::cast<nb::ndarray<nb::numpy, double> >(t[17]);
            auto k_ts    = convert_np_to_kokkos_2d(ts);
            auto ws      = nb::cast<nb::ndarray<nb::numpy, double> >(t[18]);
            auto k_ws    = convert_np_to_kokkos_1d(ws);
            auto cr      = nb::cast<nb::ndarray<nb::numpy, int> >(t[19]);
            auto k_cr    = convert_np_to_kokkos_1d(cr);
            auto nnl     = nb::cast<nb::ndarray<nb::numpy, int> >(t[20]);
            auto k_nnl   = convert_np_to_kokkos_1d(nnl);
            auto a_cr    = nb::cast<nb::ndarray<nb::numpy, int> >(t[21]);
            auto k_a_cr  = convert_np_to_kokkos_1d(a_cr);
            auto a_nnl   = nb::cast<nb::ndarray<nb::numpy, int> >(t[22]);
            auto k_a_nnl = convert_np_to_kokkos_1d(a_nnl);
            auto a_es    = nb::cast<nb::ndarray<nb::numpy, double> >(t[23]);
            auto k_a_es  = convert_np_to_kokkos_2d(a_es);
            
            gmls->setAdditionalEvaluationSitesData(k_a_cr, k_a_nnl, k_a_es);
            // restores a state that was already accepted when it was created (possibly with
            // verify_unisolvency=False), so it is not checked again
            gmls->setProblemData(k_cr, k_nnl, k_ss, k_ts, k_ws, false /*verify_unisolvency*/);

            if (t.size() == 25) {
                auto sws     = nb::cast<nb::ndarray<nb::numpy, double> >(t[24]);
                if (sws.shape(0) > 0) {
                    auto k_sws   = convert_np_to_kokkos_1d(sws);
                    gmls->setWindowSizesFromSourceSites(k_sws);
                }
            }

            nb::inst_mark_ready(self);
        })
    .def("__getstate__", [](const GMLS &gmls) { // __getstate__
            // values needed for base constructor
            auto rs   = gmls.getReconstructionSpace();
            auto psf  = gmls.getPolynomialSamplingFunctional();
            auto dsf  = gmls.getDataSamplingFunctional();
            // the requested order, not getPolynomialOrder(): some sampling functionals raise the order
            // internally, and restoring from the raised order would raise it again on the next generateAlphas
            auto po   = gmls.getRequestedPolynomialOrder();
            auto gdim = gmls.getGlobalDimensions();
            auto dst  = gmls.getDenseSolverType();
            auto pt   = gmls.getProblemType();
            auto ct   = gmls.getConstraintType();
            auto cpo  = gmls.getCurvaturePolynomialOrder();

            // values needed to get weighting types the same
            auto wt   = gmls.getWeightingType();
            auto wp0  = gmls.getWeightingParameter(0);
            auto wp1  = gmls.getWeightingParameter(1);

            auto mwt  = gmls.getManifoldWeightingType();
            auto mwp0 = gmls.getManifoldWeightingParameter(0);
            auto mwp1 = gmls.getManifoldWeightingParameter(1);

            // get all previously added targets
            auto d_lro  = const_cast<GMLS&>(gmls).getSolutionSetDevice(false)->_lro;
            auto lro    = Kokkos::create_mirror_view(d_lro);
            Kokkos::deep_copy(lro, d_lro);
            auto lro_list = nb::list();
            for (int i=0; i<lro.extent_int(0); ++i) {
                lro_list.append(lro[i]);
            }

            auto nonconst_gmls = *const_cast<Compadre::GMLS*>(&gmls);

            // get all source sites
            auto ss     = nonconst_gmls.getPointConnections()->_source_coordinates;
            auto np_ss  = convert_kokkos_to_np(ss);

            // get all target sites
            auto ts     = nonconst_gmls.getPointConnections()->_target_coordinates;
            auto np_ts  = convert_kokkos_to_np(ts);

            // get all window sizes
            auto ws     = nonconst_gmls.getWindowSizes();
            auto np_ws  = convert_kokkos_to_np(*ws);

            // get all window sizes from source sites (empty if not set)
            auto sws    = nonconst_gmls.getWindowSizesFromSourceSites();
            auto np_sws = convert_kokkos_to_np(*sws);

            // get all neighbors
            auto nl     = nonconst_gmls.getNeighborLists();
            auto cr     = nl->getNeighborLists();
            auto np_cr  = convert_kokkos_to_np(cr);
            auto nnl    = nl->getNumberOfNeighborsList();
            auto np_nnl = convert_kokkos_to_np(nnl);

            // get all additional evaluation indices
            auto a_nl     = nonconst_gmls.getAdditionalEvaluationIndices();
            auto a_cr     = a_nl->getNeighborLists();
            auto np_a_cr  = convert_kokkos_to_np(a_cr);
            auto a_nnl    = a_nl->getNumberOfNeighborsList();
            auto np_a_nnl = convert_kokkos_to_np(a_nnl);

            // get all additional evaluation coordinates
            auto a_es = nonconst_gmls.getAdditionalPointConnections()->_source_coordinates;
            auto np_a_es  = convert_kokkos_to_np(a_es);
            
            // get all relevant details from GMLS class
            return std::make_tuple(rs, psf, dsf, po, gdim, dst, pt, ct, cpo, 
                                   wt, wp0, wp1, mwt, mwp0, mwp1, lro_list,
                                   np_ss, np_ts, np_ws, np_cr, np_nnl,
                                   np_a_cr, np_a_nnl, np_a_es, np_sws);
        });

    nb::class_<NeighborLists<ParticleHelper::int_1d_view_type_in_gmls> >(m, "NeighborLists")
    .def("computeMaxNumNeighbors", &NeighborLists<ParticleHelper::int_1d_view_type_in_gmls>::computeMaxNumNeighbors, "Compute maximum number of neighbors over all neighborhoods.")
    .def("computeMinNumNeighbors", &NeighborLists<ParticleHelper::int_1d_view_type_in_gmls>::computeMinNumNeighbors, "Compute minimum number of neighbors over all neighborhoods.")
    .def("getNumberOfTargets", &NeighborLists<ParticleHelper::int_1d_view_type_in_gmls>::getNumberOfTargets, "Number of targets.")
    .def("getNumberOfNeighbors", &NeighborLists<ParticleHelper::int_1d_view_type_in_gmls>::getNumberOfNeighborsHost, nb::arg("target index"), "Get number of neighbors for target.")
    .def("getMaxNumNeighbors", &NeighborLists<ParticleHelper::int_1d_view_type_in_gmls>::getMaxNumNeighbors, "Get maximum number of neighbors over all neighborhoods.")
    .def("getMinNumNeighbors", &NeighborLists<ParticleHelper::int_1d_view_type_in_gmls>::getMinNumNeighbors, "Get minimum number of neighbors over all neighborhoods.")
    .def("getNeighbor", &NeighborLists<ParticleHelper::int_1d_view_type_in_gmls>::getNeighborHost, nb::arg("target index"), nb::arg("local neighbor number"), "Get neighbor index from target index and local neighbor number.")
    .def("getTotalNeighborsOverAllLists", &NeighborLists<ParticleHelper::int_1d_view_type_in_gmls>::getTotalNeighborsOverAllListsHost, "Get total storage size of all neighbor lists combined.");

    nb::class_<PyQuadrature>(m, "Quadrature")
    .def(nb::init<int, int, std::string>(), nb::arg("order_of_quadrature_points"), nb::arg("dimension_of_quadrature_points"), 
         nb::arg("quadrature_type") = "LINE")
    .def("validQuadrature", &Quadrature::validQuadrature, "Has quadrature been generated.")
    .def("getNumberOfQuadraturePoints", &Quadrature::getNumberOfQuadraturePoints)
    .def("getOrderOfQuadraturePoints", &Quadrature::getOrderOfQuadraturePoints)
    .def("getDimensionOfQuadraturePoints", &Quadrature::getDimensionOfQuadraturePoints)
    .def("getQuadratureType", &Quadrature::getQuadratureType)
    .def("getWeights", [] (const PyQuadrature &quadrature) {
        return convert_kokkos_to_np(quadrature.getWeights());
    })
    .def("getSites", [] (const PyQuadrature &quadrature) {
        return convert_kokkos_to_np(quadrature.getSites());
    });

    auto m_kokkos = m.def_submodule("Kokkos", R"pbdoc(
        Namespace with a subset of Kokkos functionality. KokkosParser class should be preferred.
    )pbdoc");

    m_kokkos
    .def("initialize", [](nb::list args) {
        std::vector<std::string> string_args;
        std::vector<char*> char_args;

        string_args.reserve(args.size());
        char_args.reserve(args.size() + 1);

        for (nb::handle arg : args) {
            string_args.push_back(nb::cast<std::string>(arg));
        }

        for (std::string& arg : string_args) {
            char_args.push_back(const_cast<char*>(arg.c_str()));
        }

        char_args.push_back(nullptr);

        int argc = (int)args.size();
        Kokkos::initialize(argc, char_args.data());
    })
    .def("finalize", &Kokkos::finalize)
    .def("is_initialized", &Kokkos::is_initialized)
    .def("status", &KokkosParser::status);

    nb::class_<KokkosParser>(m, "KokkosParser", R"pbdoc(
        Initializes Kokkos from the command line, or joins the Kokkos already running.

        The Kokkos arguments always come from sys.orig_argv (Python 3.10+), the
        command line given to the Python executable, together with the KOKKOS_*
        environment variables, so they cannot change during a run:

        - Run by the Python executable (sys.orig_argv is not empty): joins the
          running Kokkos if it is initialized, and otherwise initializes Kokkos
          with sys.orig_argv.
        - Embedded in a C++ program (sys.orig_argv is empty): joins the running
          Kokkos if it is initialized (the C++ program should have initialized
          it), and otherwise warns that command-line arguments are ignored and
          initializes Kokkos from the KOKKOS_* environment variables only.

        Any number of instances can be created; only the first initializes Kokkos.
        Kokkos is finalized when the last instance, and the last object using
        Kokkos memory (GMLS, ParticleHelper, Quadrature), are gone, in whatever
        order. Kokkos cannot be initialized again once it is finalized, so creating
        an instance after that raises RuntimeError.
    )pbdoc")
    .def("__init__", [](KokkosParser* self, nb::object args) { initKokkosParserFromPython(self, args); },
            nb::arg("args").none(), R"pbdoc(
        args must be sys.argv or sys.orig_argv (the same list or an equal one), and
        is accepted so that KokkosParser(sys.argv) keeps working: the arguments
        still come from sys.orig_argv. Any other list raises RuntimeError, since it
        would be ignored.
    )pbdoc")
    .def("__init__", [](KokkosParser* self) { initKokkosParserFromPython(self, nb::none()); }, R"pbdoc(
        Takes the arguments from sys.orig_argv, as described for KokkosParser.
    )pbdoc")
    .def_static("status", &KokkosParser::status);

    m.def("getNP", &GMLS::getNP, R"pbdoc(
        Get size of basis.
    )pbdoc");

    m.def("getNN", &GMLS::getNN, R"pbdoc(
        Heuristic number of neighbors.
    )pbdoc");

    m.def("Wab", &GMLS::Wab, nb::arg("r"), nb::arg("h"), nb::arg("weighting type"), nb::arg("p"), nb::arg("n"), "Evaluate weighting kernel.");

    m.def("test", [] {
        auto unittest = nb::module_::import_("unittest");
        auto os = nb::module_::import_("os");

        std::string examples_path;
        try {
            nb::object this_pycompadre = nb::module_::import_("pycompadre");
            auto location = nb::cast<std::string>(this_pycompadre.attr("__file__"));
            nb::object path = os.attr("path").attr("dirname")(location);
            examples_path = nb::cast<std::string>(path) + "/examples";
        } catch (...) {
            std::cerr << "Error getting examples path from pycompadre module." << std::endl;
        }

        bool result = false;
        try {
            printf("Running examples in: %s\n", examples_path.c_str());
            nb::object loader = unittest.attr("TestLoader")();
            nb::object tests  = loader.attr("discover")(examples_path);
            nb::object runner = unittest.attr("runner").attr("TextTestRunner")();
            result = nb::cast<bool>(runner.attr("run")(tests).attr("wasSuccessful")());
        } catch (...) {
            std::cerr << "Error running unittests." << std::endl;
        }
        return result;
    });

#ifdef COMPADRE_VERSION_MAJOR
    m.attr("__version__") = std::to_string(COMPADRE_VERSION_MAJOR) + "." + std::to_string(COMPADRE_VERSION_MINOR) + "." + std::to_string(COMPADRE_VERSION_PATCH);
#else
    m.attr("__version__") = "dev";
#endif
}

#endif


