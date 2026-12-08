/*
 * Read-only external MDAL driver for result-style XDMF temporal collections.
 *
 * Example Linux build (use the same HDF5 installation as MDAL/QGIS):
 * c++ -std=c++11 -O2 -fPIC -shared -fvisibility=hidden \
 *   external_drivers/mdalXdmfExternalDriver.cpp -o libmdal_xdmf_mesh.so \
 *   $(pkg-config --cflags --libs libxml-2.0 hdf5)
 *
 * Put the library in a directory named by MDAL_DRIVER_PATH. Supported input:
 * temporal collections or uniform grids, XY/XYZ triangle meshes and scalar
 * cell/node attributes stored in HDF5. Time values are seconds.
 */

#include "mdal_external_driver.h"

#include <libxml/parser.h>
#include <libxml/tree.h>
#include <hdf5.h>

#include <algorithm>
#include <array>
#include <cctype>
#include <climits>
#include <cmath>
#include <cstdio>
#include <limits>
#include <locale>
#include <map>
#include <memory>
#include <mutex>
#include <set>
#include <sstream>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace
{
struct H5Handle
{
  hid_t id;
  herr_t ( *close )( hid_t );
  H5Handle( hid_t value, herr_t ( *closer )( hid_t ) ): id( value ), close( closer )
  {
    if ( id < 0 ) throw std::runtime_error( "HDF5 operation failed" );
  }
  ~H5Handle() { close( id ); }
  H5Handle( const H5Handle & ) = delete;
  H5Handle &operator=( const H5Handle & ) = delete;
};

struct DataRef
{
  std::string file;
  std::string path;
  size_t count;
};

struct Dataset
{
  double time;
  DataRef data;
};

struct Group
{
  std::string name;
  int location;
  std::vector<std::pair<std::string, std::string>> metadata;
  std::vector<Dataset> datasets;
};

struct Mesh
{
  std::vector<std::array<double, 3>> vertices;
  std::vector<std::array<int, 3>> faces;
  std::vector<Group> groups;
};

std::mutex mutex;
std::map<int, Mesh> meshes;
int nextId = 0;

template<typename T, typename F>
T guard( T fallback, F f )
{
  try { return f(); }
  catch ( const std::exception &e ) { std::fprintf( stderr, "XDMF_MESH: %s\n", e.what() ); }
  catch ( ... ) { std::fprintf( stderr, "XDMF_MESH: unknown error\n" ); }
  return fallback;
}

bool isElement( const xmlNode *node, const char *name )
{
  return node && node->type == XML_ELEMENT_NODE && xmlStrEqual( node->name, BAD_CAST name );
}

std::string property( const xmlNode *node, const char *name )
{
  std::unique_ptr<xmlChar, xmlFreeFunc> value( xmlGetProp( node, BAD_CAST name ), xmlFree );
  return value ? reinterpret_cast<const char *>( value.get() ) : "";
}

xmlNode *child( xmlNode *node, const char *name )
{
  for ( xmlNode *p = node ? node->children : nullptr; p; p = p->next )
    if ( isElement( p, name ) ) return p;
  return nullptr;
}

xmlNode *requiredChild( xmlNode *node, const char *name )
{
  xmlNode *result = child( node, name );
  if ( !result ) throw std::runtime_error( std::string( "missing " ) + name );
  return result;
}

std::string trim( const std::string &text )
{
  const size_t first = text.find_first_not_of( " \t\r\n" );
  if ( first == std::string::npos ) return "";
  return text.substr( first, text.find_last_not_of( " \t\r\n" ) - first + 1 );
}

std::vector<size_t> dimensions( const std::string &text )
{
  std::istringstream input( text );
  input.imbue( std::locale::classic() );
  std::vector<size_t> result;
  std::string token;
  while ( input >> token )
  {
    if ( token.empty() || !std::all_of( token.begin(), token.end(), []( unsigned char c ) { return std::isdigit( c ); } ) )
      throw std::runtime_error( "invalid dimensions: " + text );
    size_t pos = 0;
    unsigned long long value = std::stoull( token, &pos );
    if ( pos != token.size() || value == 0 || value > INT_MAX )
      throw std::runtime_error( "invalid dimensions: " + text );
    result.push_back( static_cast<size_t>( value ) );
  }
  if ( result.empty() ) throw std::runtime_error( "missing dimensions" );
  return result;
}

size_t product( const std::vector<size_t> &dims )
{
  size_t count = 1;
  for ( size_t d : dims )
  {
    if ( d > static_cast<size_t>( INT_MAX ) / count )
      throw std::runtime_error( "data array is too large" );
    count *= d;
  }
  return count;
}

bool absolutePath( const std::string &path )
{
  return !path.empty() && ( path[0] == '/' || path[0] == '\\' ||
                            ( path.size() > 2 && path[1] == ':' && ( path[2] == '/' || path[2] == '\\' ) ) );
}

DataRef dataRef( xmlNode *item, const std::string &uri )
{
  if ( property( item, "Format" ) != "HDF" ||
       ( !property( item, "ItemType" ).empty() && property( item, "ItemType" ) != "Uniform" ) ||
       !property( item, "Reference" ).empty() )
    throw std::runtime_error( "only uniform HDF DataItems are supported" );
  std::unique_ptr<xmlChar, xmlFreeFunc> content( xmlNodeGetContent( item ), xmlFree );
  std::string text = content ? trim( reinterpret_cast<const char *>( content.get() ) ) : "";
  size_t sep = text.rfind( ":/" );
  if ( sep == std::string::npos || sep == 0 || sep + 2 >= text.size() )
    throw std::runtime_error( "invalid HDF DataItem reference: " + text );
  std::string file = text.substr( 0, sep );
  if ( !absolutePath( file ) )
  {
    size_t slash = uri.find_last_of( "/\\" );
    if ( slash != std::string::npos ) file = uri.substr( 0, slash + 1 ) + file;
  }
  return { file, text.substr( sep + 1 ), product( dimensions( property( item, "Dimensions" ) ) ) };
}

// Verify the HDF shape and type even for lazily read attributes.
void inspectData( const DataRef &ref, H5T_class_t expected )
{
  H5Handle file( H5Fopen( ref.file.c_str(), H5F_ACC_RDONLY, H5P_DEFAULT ), H5Fclose );
  H5Handle dataset( H5Dopen2( file.id, ref.path.c_str(), H5P_DEFAULT ), H5Dclose );
  H5Handle space( H5Dget_space( dataset.id ), H5Sclose );
  H5Handle type( H5Dget_type( dataset.id ), H5Tclose );
  hssize_t count = H5Sget_simple_extent_npoints( space.id );
  H5T_class_t actual = H5Tget_class( type.id );
  if ( count < 0 || static_cast<unsigned long long>( count ) != ref.count ||
       ( expected == H5T_INTEGER ? actual != H5T_INTEGER : ( actual != H5T_INTEGER && actual != H5T_FLOAT ) ) )
    throw std::runtime_error( "HDF dataset has incorrect size or type: " + ref.file + ":" + ref.path );
}

template<typename T>
std::vector<T> readData( const DataRef &ref, hid_t nativeType )
{
  H5Handle file( H5Fopen( ref.file.c_str(), H5F_ACC_RDONLY, H5P_DEFAULT ), H5Fclose );
  H5Handle dataset( H5Dopen2( file.id, ref.path.c_str(), H5P_DEFAULT ), H5Dclose );
  H5Handle space( H5Dget_space( dataset.id ), H5Sclose );
  if ( H5Sget_simple_extent_npoints( space.id ) != static_cast<hssize_t>( ref.count ) )
    throw std::runtime_error( "HDF dataset size changed: " + ref.path );
  std::vector<T> values( ref.count );
  if ( H5Dread( dataset.id, nativeType, H5S_ALL, H5S_ALL, H5P_DEFAULT, values.data() ) < 0 )
    throw std::runtime_error( "cannot read HDF dataset: " + ref.path );
  return values;
}

double parseTime( const std::string &text )
{
  std::istringstream input( text );
  input.imbue( std::locale::classic() );
  double value;
  if ( !( input >> value ) || !std::isfinite( value ) )
    throw std::runtime_error( "invalid time: " + text );
  input >> std::ws;
  if ( !input.eof() ) throw std::runtime_error( "invalid time: " + text );
  return value / 3600.0;
}

struct Geometry
{
  std::vector<std::array<double, 3>> vertices;
  std::vector<std::array<int, 3>> faces;
};

Geometry readGeometry( xmlNode *grid, const std::string &uri )
{
  xmlNode *geometry = requiredChild( grid, "Geometry" );
  xmlNode *topology = requiredChild( grid, "Topology" );
  if ( !property( geometry, "Reference" ).empty() || !property( topology, "Reference" ).empty() )
    throw std::runtime_error( "referenced geometry or topology is not supported" );
  const std::string geometryType = property( geometry, "GeometryType" );
  size_t components = geometryType == "XY" ? 2 : geometryType == "XYZ" ? 3 : 0;
  if ( !components || property( topology, "TopologyType" ) != "Triangle" )
    throw std::runtime_error( "only XY/XYZ triangle meshes are supported" );
  xmlNode *coordinates = requiredChild( geometry, "DataItem" );
  std::vector<size_t> shape = dimensions( property( coordinates, "Dimensions" ) );
  if ( shape.size() != 2 || shape[1] != components )
    throw std::runtime_error( "invalid geometry dimensions" );
  DataRef coords = dataRef( coordinates, uri );
  inspectData( coords, H5T_FLOAT );
  std::vector<double> rawVertices = readData<double>( coords, H5T_NATIVE_DOUBLE );
  Geometry result;
  for ( size_t i = 0; i < shape[0]; ++i )
  {
    std::array<double, 3> vertex = {{ rawVertices[i * components], rawVertices[i * components + 1],
                                       components == 3 ? rawVertices[i * components + 2] : 0.0 }};
    if ( !std::isfinite( vertex[0] ) || !std::isfinite( vertex[1] ) || !std::isfinite( vertex[2] ) )
      throw std::runtime_error( "non-finite vertex coordinates" );
    result.vertices.push_back( vertex );
  }

  std::vector<size_t> elements = dimensions( property( topology, "NumberOfElements" ) );
  if ( elements.size() != 1 || elements[0] > static_cast<size_t>( INT_MAX ) / 3 )
    throw std::runtime_error( "invalid number of triangle elements" );
  xmlNode *connectivity = requiredChild( topology, "DataItem" );
  DataRef indices = dataRef( connectivity, uri );
  if ( indices.count != elements[0] * 3 ) throw std::runtime_error( "invalid triangle connectivity size" );
  inspectData( indices, H5T_INTEGER );
  std::vector<long long> rawFaces = readData<long long>( indices, H5T_NATIVE_LLONG );
  for ( size_t i = 0; i < elements[0]; ++i )
  {
    std::array<int, 3> face;
    for ( size_t j = 0; j < 3; ++j )
    {
      long long index = rawFaces[i * 3 + j];
      if ( index < 0 || static_cast<unsigned long long>( index ) >= result.vertices.size() )
        throw std::runtime_error( "triangle vertex index out of range" );
      face[j] = static_cast<int>( index );
    }
    result.faces.push_back( face );
  }
  return result;
}

bool validExtension( const char *uri )
{
  if ( !uri ) return false;
  std::string path( uri );
  size_t dot = path.find_last_of( '.' );
  if ( dot == std::string::npos ) return false;
  std::string ext = path.substr( dot );
  std::transform( ext.begin(), ext.end(), ext.begin(), []( unsigned char c ) { return static_cast<char>( std::tolower( c ) ); } );
  return ext == ".xmf" || ext == ".xdmf";
}

using Document = std::unique_ptr<xmlDoc, decltype( &xmlFreeDoc )>;
Document readDocument( const char *uri )
{
  Document doc( xmlReadFile( uri, nullptr, XML_PARSE_NONET | XML_PARSE_NOERROR | XML_PARSE_NOWARNING ), &xmlFreeDoc );
  if ( !doc || !isElement( xmlDocGetRootElement( doc.get() ), "Xdmf" ) )
    throw std::runtime_error( "invalid XDMF document" );
  if ( doc->intSubset || doc->extSubset ) throw std::runtime_error( "DTD declarations are not supported" );
  return doc;
}

xmlNode *firstGrid( xmlDoc *doc )
{
  return child( child( xmlDocGetRootElement( doc ), "Domain" ), "Grid" );
}

bool supportedGrid( xmlNode *grid )
{
  if ( !grid ) return false;
  if ( property( grid, "GridType" ) == "Collection" )
  {
    if ( property( grid, "CollectionType" ) != "Temporal" ) return false;
    grid = child( grid, "Grid" );
  }
  if ( !grid || ( !property( grid, "GridType" ).empty() && property( grid, "GridType" ) != "Uniform" ) ) return false;
  xmlNode *geometry = child( grid, "Geometry" );
  xmlNode *topology = child( grid, "Topology" );
  return geometry && topology && ( property( geometry, "GeometryType" ) == "XY" || property( geometry, "GeometryType" ) == "XYZ" ) &&
         property( topology, "TopologyType" ) == "Triangle" && child( geometry, "DataItem" ) && child( topology, "DataItem" );
}

Mesh loadMesh( const std::string &uri, const char *name )
{
  Document doc = readDocument( uri.c_str() );
  xmlNode *rootGrid = firstGrid( doc.get() );
  if ( !supportedGrid( rootGrid ) ) throw std::runtime_error( "unsupported or missing XDMF grid" );
  if ( name && *name && property( rootGrid, "Name" ) != name )
    throw std::runtime_error( "requested mesh name not found" );
  bool temporal = property( rootGrid, "GridType" ) == "Collection";
  std::vector<std::pair<double, xmlNode *>> grids;
  if ( temporal )
  {
    for ( xmlNode *p = rootGrid->children; p; p = p->next )
      if ( isElement( p, "Grid" ) )
      {
        if ( !supportedGrid( p ) || property( p, "GridType" ) == "Collection" )
          throw std::runtime_error( "unsupported timestep grid" );
        grids.emplace_back( parseTime( property( requiredChild( p, "Time" ), "Value" ) ), p );
      }
  }
  else
  {
    xmlNode *time = child( rootGrid, "Time" );
    grids.emplace_back( time ? parseTime( property( time, "Value" ) ) : 0.0, rootGrid );
  }
  if ( grids.empty() ) throw std::runtime_error( "temporal collection contains no grids" );
  std::stable_sort( grids.begin(), grids.end(), []( const std::pair<double, xmlNode *> &a, const std::pair<double, xmlNode *> &b ) { return a.first < b.first; } );

  Mesh mesh;
  bool first = true;
  std::set<double> times;
  for ( const auto &entry : grids )
  {
    Geometry current = readGeometry( entry.second, uri );
    if ( first )
    {
      mesh.vertices = std::move( current.vertices );
      mesh.faces = std::move( current.faces );
      first = false;
    }
    else if ( mesh.vertices != current.vertices || mesh.faces != current.faces )
      throw std::runtime_error( "mesh geometry or topology changes between timesteps" );

    if ( !times.insert( entry.first ).second )
    {
      std::fprintf( stderr, "XDMF_MESH: duplicate time ignored\n" );
      continue;
    }
    std::set<std::pair<std::string, int>> seen;
    for ( xmlNode *attr = entry.second->children; attr; attr = attr->next )
    {
      if ( !isElement( attr, "Attribute" ) ) continue;
      std::string type = property( attr, "AttributeType" );
      if ( !type.empty() && type != "Scalar" )
        throw std::runtime_error( "only scalar attributes are supported" );
      std::string center = property( attr, "Center" );
      int location = center == "Cell" ? 2 : center == "Node" ? 1 : 0;
      std::string attrName = property( attr, "Name" );
      if ( !location || attrName.empty() ) throw std::runtime_error( "unsupported attribute center or missing name" );
      if ( !seen.emplace( attrName, location ).second ) throw std::runtime_error( "duplicate attribute in timestep: " + attrName );
      xmlNode *item = requiredChild( attr, "DataItem" );
      DataRef ref = dataRef( item, uri );
      size_t expected = location == 2 ? mesh.faces.size() : mesh.vertices.size();
      if ( ref.count != expected ) throw std::runtime_error( "attribute size does not match mesh: " + attrName );
      inspectData( ref, H5T_FLOAT );
      std::string units = property( item, "Units" );
      auto group = std::find_if( mesh.groups.begin(), mesh.groups.end(), [&]( const Group &g ) { return g.name == attrName && g.location == location; } );
      if ( group == mesh.groups.end() )
      {
        Group newGroup;
        newGroup.name = attrName;
        newGroup.location = location;
        if ( !units.empty() ) newGroup.metadata.emplace_back( "units", units );
        newGroup.metadata.emplace_back( "time_units", "seconds" );
        newGroup.metadata.emplace_back( "source_center", center );
        mesh.groups.push_back( std::move( newGroup ) );
        group = mesh.groups.end() - 1;
      }
      else
      {
        auto unit = std::find_if( group->metadata.begin(), group->metadata.end(), []( const std::pair<std::string, std::string> &m ) { return m.first == "units"; } );
        if ( ( unit == group->metadata.end() ? "" : unit->second ) != units )
          throw std::runtime_error( "attribute units change between timesteps: " + attrName );
      }
      group->datasets.push_back( { entry.first, std::move( ref ) } );
    }
  }
  std::set<std::string> duplicateNames;
  for ( const Group &g : mesh.groups )
    for ( const Group &other : mesh.groups )
      if ( g.name == other.name && g.location != other.location ) duplicateNames.insert( g.name );
  for ( Group &g : mesh.groups )
    if ( duplicateNames.count( g.name ) ) g.name += g.location == 1 ? "_node" : "_cell";
  return mesh;
}

Mesh *findMesh( int id )
{
  auto it = meshes.find( id );
  return it == meshes.end() ? nullptr : &it->second;
}
Group *findGroup( int id, int index )
{
  Mesh *mesh = findMesh( id );
  return mesh && index >= 0 && static_cast<size_t>( index ) < mesh->groups.size() ? &mesh->groups[index] : nullptr;
}
Dataset *findDataset( int id, int group, int index )
{
  Group *g = findGroup( id, group );
  return g && index >= 0 && static_cast<size_t>( index ) < g->datasets.size() ? &g->datasets[index] : nullptr;
}
}

extern "C"
{
const char *MDAL_DRIVER_driverName() { return "XDMF_MESH"; }
const char *MDAL_DRIVER_driverLongName() { return "XDMF mesh (external)"; }
const char *MDAL_DRIVER_filters() { return "*.xmf *.xdmf"; }
int MDAL_DRIVER_capabilities() { return 1; }
int MDAL_DRIVER_maxVertexPerFace() { return 3; }

bool MDAL_DRIVER_canReadMesh( const char *uri )
{
  return guard<bool>( false, [&]()
  {
    if ( !validExtension( uri ) ) return false;
    Document doc = readDocument( uri );
    return supportedGrid( firstGrid( doc.get() ) );
  } );
}
int MDAL_DRIVER_openMesh( const char *uri, const char *name )
{
  return guard<int>( -1, [&]()
  {
    if ( !validExtension( uri ) ) throw std::runtime_error( "invalid XDMF filename" );
    std::lock_guard<std::mutex> lock( mutex );
    Mesh mesh = loadMesh( uri, name );
    if ( nextId == INT_MAX ) throw std::runtime_error( "mesh ID limit reached" );
    int id = nextId++;
    meshes.emplace( id, std::move( mesh ) );
    return id;
  } );
}
void MDAL_DRIVER_closeMesh( int id )
{
  guard<int>( 0, [&]() { std::lock_guard<std::mutex> lock( mutex ); meshes.erase( id ); return 0; } );
}
int MDAL_DRIVER_M_vertexCount( int id )
{
  return guard<int>( -1, [&]() { std::lock_guard<std::mutex> lock( mutex ); Mesh *m = findMesh( id ); return m ? static_cast<int>( m->vertices.size() ) : -1; } );
}
int MDAL_DRIVER_M_faceCount( int id )
{
  return guard<int>( -1, [&]() { std::lock_guard<std::mutex> lock( mutex ); Mesh *m = findMesh( id ); return m ? static_cast<int>( m->faces.size() ) : -1; } );
}
int MDAL_DRIVER_M_edgeCount( int id )
{
  return guard<int>( -1, [&]() { std::lock_guard<std::mutex> lock( mutex ); return findMesh( id ) ? 0 : -1; } );
}
void MDAL_DRIVER_M_extent( int id, double *xmin, double *xmax, double *ymin, double *ymax )
{
  guard<int>( 0, [&]()
  {
    if ( !xmin || !xmax || !ymin || !ymax ) throw std::runtime_error( "null extent buffer" );
    *xmin = *xmax = *ymin = *ymax = std::numeric_limits<double>::quiet_NaN();
    std::lock_guard<std::mutex> lock( mutex );
    Mesh *m = findMesh( id );
    if ( !m || m->vertices.empty() ) return 0;
    *xmin = *xmax = m->vertices[0][0]; *ymin = *ymax = m->vertices[0][1];
    for ( const auto &v : m->vertices )
    {
      *xmin = std::min( *xmin, v[0] ); *xmax = std::max( *xmax, v[0] );
      *ymin = std::min( *ymin, v[1] ); *ymax = std::max( *ymax, v[1] );
    }
    return 0;
  } );
}
const char *MDAL_DRIVER_M_projection( int ) { return ""; }
int MDAL_DRIVER_M_vertices( int id, int start, int count, double *buffer )
{
  return guard<int>( -1, [&]()
  {
    std::lock_guard<std::mutex> lock( mutex );
    Mesh *m = findMesh( id );
    if ( !m || start < 0 || count < 0 || ( count && !buffer ) ) return -1;
    if ( static_cast<size_t>( start ) >= m->vertices.size() ) return 0;
    int n = static_cast<int>( std::min( static_cast<size_t>( count ), m->vertices.size() - start ) );
    for ( int i = 0; i < n; ++i )
      for ( int j = 0; j < 3; ++j ) buffer[static_cast<size_t>( i ) * 3 + j] = m->vertices[start + i][j];
    return n;
  } );
}
int MDAL_DRIVER_M_faces( int id, int start, int count, int *offsets, int length, int *indices )
{
  return guard<int>( -1, [&]()
  {
    std::lock_guard<std::mutex> lock( mutex );
    Mesh *m = findMesh( id );
    if ( !m || start < 0 || count < 0 || length < 0 || ( count && !offsets ) || ( length && !indices ) ) return -1;
    if ( static_cast<size_t>( start ) >= m->faces.size() ) return 0;
    int n = std::min( static_cast<int>( std::min( static_cast<size_t>( count ), m->faces.size() - start ) ), length / 3 );
    for ( int i = 0; i < n; ++i )
    {
      for ( int j = 0; j < 3; ++j ) indices[i * 3 + j] = m->faces[start + i][j];
      offsets[i] = ( i + 1 ) * 3;
    }
    return n;
  } );
}
int MDAL_DRIVER_M_edges( int id, int start, int count, int *, int * )
{
  return guard<int>( -1, [&]() { std::lock_guard<std::mutex> lock( mutex ); return findMesh( id ) && start >= 0 && count >= 0 ? 0 : -1; } );
}
int MDAL_DRIVER_M_datasetGroupCount( int id )
{
  return guard<int>( -1, [&]() { std::lock_guard<std::mutex> lock( mutex ); Mesh *m = findMesh( id ); return m ? static_cast<int>( m->groups.size() ) : -1; } );
}
const char *MDAL_DRIVER_G_groupName( int id, int group )
{
  return guard<const char *>( "", [&]() { std::lock_guard<std::mutex> lock( mutex ); Group *g = findGroup( id, group ); return g ? g->name.c_str() : ""; } );
}
const char *MDAL_DRIVER_G_referenceTime( int, int ) { return ""; }
int MDAL_DRIVER_G_metadataCount( int id, int group )
{
  return guard<int>( -1, [&]() { std::lock_guard<std::mutex> lock( mutex ); Group *g = findGroup( id, group ); return g ? static_cast<int>( g->metadata.size() ) : -1; } );
}
const char *MDAL_DRIVER_G_metadataKey( int id, int group, int index )
{
  return guard<const char *>( "", [&]() { std::lock_guard<std::mutex> lock( mutex ); Group *g = findGroup( id, group ); return g && index >= 0 && static_cast<size_t>( index ) < g->metadata.size() ? g->metadata[index].first.c_str() : ""; } );
}
const char *MDAL_DRIVER_G_metadataValue( int id, int group, int index )
{
  return guard<const char *>( "", [&]() { std::lock_guard<std::mutex> lock( mutex ); Group *g = findGroup( id, group ); return g && index >= 0 && static_cast<size_t>( index ) < g->metadata.size() ? g->metadata[index].second.c_str() : ""; } );
}
bool MDAL_DRIVER_G_datasetsDescription( int id, int group, bool *scalar, int *location, int *count )
{
  return guard<bool>( false, [&]()
  {
    std::lock_guard<std::mutex> lock( mutex ); Group *g = findGroup( id, group );
    if ( !g || !scalar || !location || !count ) return false;
    *scalar = true; *location = g->location; *count = static_cast<int>( g->datasets.size() ); return true;
  } );
}
double MDAL_DRIVER_D_time( int id, int group, int index, bool *ok )
{
  if ( ok ) *ok = false;
  return guard<double>( 0.0, [&]()
  {
    std::lock_guard<std::mutex> lock( mutex ); Dataset *d = findDataset( id, group, index );
    if ( !d || !ok ) return 0.0;
    *ok = true; return d->time;
  } );
}
int MDAL_DRIVER_D_data( int id, int group, int index, int start, int count, double *buffer )
{
  return guard<int>( 0, [&]()
  {
    std::lock_guard<std::mutex> lock( mutex ); Dataset *d = findDataset( id, group, index );
    if ( !d || start < 0 || count < 0 || ( count && !buffer ) ) throw std::runtime_error( "invalid dataset read request" );
    if ( static_cast<size_t>( start ) >= d->data.count || count == 0 ) return 0;
    int n = static_cast<int>( std::min( static_cast<size_t>( count ), d->data.count - start ) );
    H5Handle file( H5Fopen( d->data.file.c_str(), H5F_ACC_RDONLY, H5P_DEFAULT ), H5Fclose );
    H5Handle dataset( H5Dopen2( file.id, d->data.path.c_str(), H5P_DEFAULT ), H5Dclose );
    H5Handle space( H5Dget_space( dataset.id ), H5Sclose );
    if ( H5Sget_simple_extent_npoints( space.id ) != static_cast<hssize_t>( d->data.count ) )
      throw std::runtime_error( "HDF dataset size changed: " + d->data.path );
    if ( H5Sget_simple_extent_ndims( space.id ) == 1 )
    {
      hsize_t offset = static_cast<hsize_t>( start ), size = static_cast<hsize_t>( n );
      if ( H5Sselect_hyperslab( space.id, H5S_SELECT_SET, &offset, nullptr, &size, nullptr ) < 0 )
        throw std::runtime_error( "cannot select HDF dataset values: " + d->data.path );
      H5Handle memory( H5Screate_simple( 1, &size, nullptr ), H5Sclose );
      if ( H5Dread( dataset.id, H5T_NATIVE_DOUBLE, memory.id, space.id, H5P_DEFAULT, buffer ) < 0 )
        throw std::runtime_error( "cannot read HDF dataset: " + d->data.path );
    }
    else
    {
      std::vector<double> values( d->data.count );
      if ( H5Dread( dataset.id, H5T_NATIVE_DOUBLE, H5S_ALL, H5S_ALL, H5P_DEFAULT, values.data() ) < 0 )
        throw std::runtime_error( "cannot read HDF dataset: " + d->data.path );
      std::copy_n( values.begin() + start, n, buffer );
    }
    return n;
  } );
}
bool MDAL_DRIVER_D_hasActiveFlagCapability( int, int, int ) { return false; }
int MDAL_DRIVER_D_activeFlags( int id, int group, int index, int, int, int * )
{
  return guard<int>( -1, [&]() { std::lock_guard<std::mutex> lock( mutex ); return findDataset( id, group, index ) ? 0 : -1; } );
}
int MDAL_DRIVER_D_maximumVerticalLevelCount( int, int, int ) { return 0; }
int MDAL_DRIVER_D_volumeCount( int, int, int ) { return 0; }
int MDAL_DRIVER_D_verticalLevelCountData( int, int, int, int, int, int * ) { return 0; }
int MDAL_DRIVER_D_verticalLevelData( int, int, int, int, int, double * ) { return 0; }
int MDAL_DRIVER_D_faceToVolumeData( int, int, int, int, int, int * ) { return 0; }
void MDAL_DRIVER_D_unload( int, int, int ) {}
}
